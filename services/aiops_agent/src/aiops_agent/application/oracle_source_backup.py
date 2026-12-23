"""Oracle 服务端人工和 SSH 备份共用的固定程序与绑定指纹。"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import PurePosixPath
from shlex import quote
from uuid import UUID

from aiops_agent.application.data_protection_backup import (
    backup_template, render_backup, valid_oracle_pdb_name, validate_backup_parameters,
)
from aiops_agent.application.oracle_backup_inventory import oracle_backup_inventory
from platform_core.contracts.aiops.configuration import DATABASE_VERSION_PREFIXES
from platform_core.contracts.aiops.data_protection import ORACLE_SOURCE_BACKUP_TOOLS, OracleBackupSourceIdentity


ORACLE_SSH_COMMAND = "aiops-oracle-backup-v1"
ORACLE_SSH_PROTOCOL = "AIOPS_ORACLE_V2"
ORACLE_SSH_CREDENTIAL_KIND = "protection_backup_ssh"
_TEMPLATE_RUN_ID = UUID("11111111-2222-7333-8444-555555555555")
_TEMPLATE_TAG = "AIOPS_" + _TEMPLATE_RUN_ID.hex[-24:].upper()


@dataclass(frozen=True)
class OracleSourceBackup:
    target_id: UUID
    revision: int
    version: str
    container_scope: str
    pdb_name: str | None
    identity: OracleBackupSourceIdentity
    profile: str


def oracle_source_available(target):
    return (
        target.db_type == "ORACLE"
        and getattr(target, "deployment_type", None) == "SINGLE_INSTANCE"
        and getattr(target, "db_role", None) == "PRIMARY"
        and getattr(target, "oracle_container_scope", None) in ("CDB_ROOT", "PDB", "NON_CDB")
        and backup_template("RMAN_SCRIPT", target.version_code) is not None
    )


def validate_oracle_source_settings(target, settings):
    execution = settings.backup_execution
    if (not oracle_source_available(target) or target.status != "ENABLED"
        or settings.tool not in ORACLE_SOURCE_BACKUP_TOOLS or not execution or execution.tool != settings.tool):
        raise ValueError("此目标未启用或不支持 Oracle 服务端备份")
    validate_backup_parameters(settings)
    if settings.tool == "RMAN_SCRIPT" and settings.backup_scheduled:
        raise ValueError("手动脚本不使用 AIOps 备份周期")
    is_pdb = target.oracle_container_scope == "PDB"
    pdb_name = (getattr(target, "oracle_pdb_name", None) or "").upper() if is_pdb else None
    if is_pdb:
        if not valid_oracle_pdb_name(pdb_name) or settings.oracle_backup_scope not in ("PDB", "DATABASE"):
            raise ValueError("绑定 PDB 时需要有效的 Target PDB 名称和备份范围")
        if settings.oracle_backup_scope == "DATABASE" and not execution.allow_cdb_backup:
            raise ValueError("备份整个 CDB 前请确认 DBA 授权")
    elif settings.oracle_backup_scope is not None or execution.allow_cdb_backup:
        raise ValueError("只有绑定 PDB 时才能配置整 CDB 授权")
    return pdb_name


def oracle_source_backup(target, resource_id, settings, identity):
    pdb_name = validate_oracle_source_settings(target, settings)
    if bool(pdb_name) != bool(identity.pdb_guid) or (not pdb_name and not identity.dbid):
        raise ValueError("Target 探测身份与 Oracle 备份范围不一致")
    execution = settings.backup_execution
    parameters = (
        ORACLE_SSH_PROTOCOL, backup_template(settings.tool, target.version_code).revision,
        str(resource_id), str(target.target_id), target.row_version, target.version_code,
        target.oracle_container_scope, pdb_name, settings.tool, settings.oracle_backup_scope,
        execution.oracle_sid, identity.dbid, identity.db_unique_name.upper(), identity.pdb_dbid,
        (identity.pdb_guid or "").upper(), settings.backup_directory, settings.backup_parallelism,
    )
    digest = sha256(json.dumps(parameters, separators=(",", ":")).encode()).hexdigest()
    return OracleSourceBackup(
        target.target_id, target.row_version, target.version_code, target.oracle_container_scope, pdb_name, identity, digest,
    )


def matching_oracle_source(source, settings, observed):
    anchor = source.identity
    return (
        observed.dbid is not None
        and (anchor.dbid is None or anchor.dbid == observed.dbid)
        and anchor.db_unique_name.upper() == observed.db_unique_name.upper()
        and anchor.pdb_dbid == observed.pdb_dbid
        and (anchor.pdb_guid or "").upper() == (observed.pdb_guid or "").upper()
        and (not settings.backup_execution.oracle_sid or settings.backup_execution.oracle_sid == observed.oracle_sid)
    )


def oracle_manual_profile(source, identity):
    return sha256(f"{source.profile}:{identity.dbid}:{identity.oracle_sid or ''}".encode()).hexdigest()


def _queries(source, settings):
    identity = source.identity
    cdb = "NO" if source.container_scope == "NON_CDB" else "YES"
    container = "" if cdb == "NO" else " and sys_context('USERENV','CON_NAME')='CDB$ROOT'"
    versions = DATABASE_VERSION_PREFIXES[("ORACLE", source.version)]
    version = " or ".join(f"i.version_full like '{prefix}%'" for prefix in versions)
    selected_pdb = source.pdb_name if settings.oracle_backup_scope == "PDB" else None
    guid = identity.pdb_guid.upper() if identity.pdb_guid else None
    pdb_check = "1=1"
    undo_check = "1=1"
    if source.pdb_name:
        pdb = (f"from v$pdbs p where p.con_id>2 and p.name='{source.pdb_name}' and p.guid=hextoraw('{guid}')"
               f" and p.dbid={identity.pdb_dbid}"
               " and p.open_mode in ('READ ONLY','READ WRITE')")
        pdb_check = f"exists (select 1 {pdb})"
        if selected_pdb:
            undo_check = f"exists (select 1 {pdb} and p.local_undo=1)"
    conditions = {
        "BACKUP_SOURCE_MISMATCH": (
            (f"d.dbid={identity.dbid} and " if identity.dbid is not None else "")
            + f"upper(d.db_unique_name)='{identity.db_unique_name.upper()}'"
            f" and d.cdb='{cdb}'{container}"
            " and d.database_role='PRIMARY' and d.open_mode='READ WRITE'"
            " and exists (select 1 from v$parameter where name='cluster_database' and upper(value)='FALSE')"
        ),
        "BACKUP_VERSION_MISMATCH": f"({version})",
        "ORACLE_ARCHIVELOG_REQUIRED": "d.log_mode='ARCHIVELOG'",
        "ORACLE_SPFILE_REQUIRED": "exists (select 1 from v$parameter where name='spfile' and value is not null)",
        "ORACLE_PDB_IDENTITY_UNVERIFIED": pdb_check,
        "ORACLE_PDB_LOCAL_UNDO_REQUIRED": undo_check,
    }
    from_clause = "from v$database d cross join v$instance i"
    where = " and ".join(f"({condition})" for condition in conditions.values())
    probe = "select 'AIOPS_CHECK|'||case " + " ".join(
        f"when (case when ({check}) then 0 else 1 end)=1 then '{code}'" for code, check in conditions.items()
    ) + f" else 'READY|'||to_char(d.dbid, 'FM9999999990') end {from_clause};"
    # 发现只依赖 Target 锚点；预检和 RMAN 执行另外要求冻结的 CDB / NON_CDB DBID。
    guard = ("declare n number; begin "
             f"select count(*) into n {from_clause} where {where} and d.dbid=__SOURCE_DBID__; "
             "if n <> 1 then raise_application_error(-20041, 'AIOps backup binding changed'); end if; end;")
    invocation = render_backup(settings, _TEMPLATE_RUN_ID, db_version=source.version, oracle_pdb_name=selected_pdb)
    command = invocation.command_file.replace("RUN {\n", f'RUN {{\n  SQL "{guard}";\n', 1)
    inventory = oracle_backup_inventory(
        PurePosixPath(invocation.output_directory), pdb_name=selected_pdb, pdb_guid=guid if selected_pdb else None,
    )
    return probe, guard, command, inventory


def render_oracle_source_script(source, settings, *, manual_id: UUID | None = None, identity=None):
    if (manual_id is not None) != (settings.tool == "RMAN_SCRIPT"):
        raise ValueError("脚本模式与备份计划不一致")
    probe, guard, command, inventory = _queries(source, settings)
    return (
        "#!/bin/bash\n"
        "# 由 AIOps 生成。以 Oracle 服务端的非 root OS SYSBACKUP 用户运行；不要修改绑定。\n"
        + f"profile={quote(oracle_manual_profile(source, identity) if manual_id and identity else source.profile)}\n"
        + f"repo={quote(settings.backup_directory)}\n"
        + f"manual_id={quote(str(manual_id) if manual_id else '')}\n"
        + f"manual_dbid={quote(str(identity.dbid) if identity else '-')}\n"
        + f"manual_sid={quote(identity.oracle_sid or '-' if identity else '-')}\n"
        + f"sid_override={quote(settings.backup_execution.oracle_sid or '')}\n"
        + f"expected_unique_name={quote(source.identity.db_unique_name.upper())}\n"
        + f"expected_pdb_dbid={quote(str(source.identity.pdb_dbid or '-'))}\n"
        + f"expected_pdb_guid={quote((source.identity.pdb_guid or '-').upper())}\n"
        + f"protocol={ORACLE_SSH_PROTOCOL}\nentry={ORACLE_SSH_COMMAND}\n"
        + f"template_run_id={_TEMPLATE_RUN_ID}\ntemplate_tag={_TEMPLATE_TAG}\n"
        + (_DISCOVER_SHELL + (_BACKUP_SHELL if manual_id is None or identity else ""))
        .replace("__PROBE_SQL__", probe).replace("__GUARD_SQL__", guard)
        .replace("__BACKUP_RMAN__", command.rstrip()).replace("__INVENTORY_SQL__", inventory)
    )


_DISCOVER_SHELL = r"""set -eu
umask 077
export PATH=/usr/bin:/bin LC_ALL=C NLS_LANG=AMERICAN_AMERICA.AL32UTF8
unset TWO_TASK LOCAL ORACLE_PDB_SID TNS_ADMIN SQLPATH ORACLE_PATH
cd /

if [[ -n "$manual_id" ]]; then
    [[ $# -eq 0 && -z "${SSH_ORIGINAL_COMMAND:-}" ]] || exit 64
    run_id=$manual_id
    expected_dbid=$manual_dbid expected_sid=$manual_sid
    if [[ "$expected_dbid" == - ]]; then mode=DISCOVER; else mode=BACKUP; fi
else
    [[ $# -eq 0 && "${SSH_ORIGINAL_COMMAND:-}" == "$entry" ]] || exit 64
    IFS=' ' read -r -t 5 -n 240 proto mode supplied_profile run_id expected_dbid expected_sid extra || exit 64
    [[ "$proto" == "$protocol" && -z "$extra" ]] || exit 64
    [[ "$run_id" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$ ]] || exit 64
    if [[ "$supplied_profile" != "$profile" ]]; then
        printf '%s|%s|%s|BINDING_CHANGED\n' "$protocol" "$supplied_profile" "$run_id"
        exit 1
    fi
fi
if [[ "$mode" == DISCOVER ]]; then
    [[ "$expected_dbid" == - && "$expected_sid" == - ]] || exit 64
else
    [[ "$mode" == PRECHECK || "$mode" == BACKUP ]] || exit 64
    [[ "$expected_dbid" =~ ^[1-9][0-9]{0,9}$ ]] || exit 64
    [[ "$expected_sid" =~ ^[a-zA-Z][a-zA-Z0-9_]{0,63}$ || ( -n "$manual_id" && "$expected_sid" == - ) ]] || exit 64
fi
started=$(date -u '+%Y-%m-%dT%H:%M:%S.%6NZ')

finish() {
    local outcome=$1 result=FAILED
    if [[ -z "$manual_id" ]]; then
        printf '%s|%s|%s|%s%s\n' "$protocol" "$profile" "$run_id" "$outcome" "${2:+|$2}"
    elif [[ "$mode" == DISCOVER ]]; then
        printf 'AIOps Oracle RMAN: %s\n' "$outcome" >&2
    else
        if [[ "$outcome" == VERIFIED ]]; then result=VERIFIED; fi
        printf '{"format_version":1,"profile":"%s","run_id":"%s","started_at":"%s","completed_at":"%s","outcome":"%s"}\n' \
            "$profile" "$run_id" "$started" "$(date -u '+%Y-%m-%dT%H:%M:%S.%6NZ')" "$result"
        printf 'AIOps Oracle RMAN: %s\n' "$outcome" >&2
    fi
    [[ "$outcome" == VERIFIED || "$outcome" == READY ]] || exit 1
    exit 0
}

[[ "$EUID" -ne 0 ]] || finish ORACLE_SOURCE_OS_AUTH
if [[ -n "$sid_override" ]]; then ORACLE_SID=$sid_override; fi
[[ "${ORACLE_SID:-}" =~ ^[a-zA-Z][a-zA-Z0-9_]{0,63}$ ]] || finish ORACLE_SOURCE_SID_REQUIRED
[[ "$expected_sid" == - || "$expected_sid" == "$ORACLE_SID" ]] || finish BACKUP_SOURCE_MISMATCH
[[ "${ORACLE_HOME:-}" == /* && -x "$ORACLE_HOME/bin/sqlplus" ]] \
    || finish ORACLE_SOURCE_TOOLS
export ORACLE_HOME ORACLE_SID
export LD_LIBRARY_PATH="$ORACLE_HOME/lib"

sql() {
    {
        printf '%s\n' 'whenever oserror exit failure' 'whenever sqlerror exit failure' \
            'set sqlblanklines on' 'set heading off feedback off pagesize 0 linesize 32767 trimout on verify off define off' "$1" 'exit success'
    } | "$ORACLE_HOME/bin/sqlplus" -L -s '/ as sysbackup' 2>&1
}
has_oracle_error() {
    grep -Eq '^[[:space:]]*(RMAN-00569|ORA-[0-9]{5}|SP2-[0-9]{4}):' <<< "$1"
}
probe=$(cat <<'AIOPS_SQL'
__PROBE_SQL__
AIOPS_SQL
)
facts=$(sql "$probe") || finish ORACLE_SOURCE_OS_AUTH
has_oracle_error "$facts" && finish ORACLE_SOURCE_OS_AUTH
result=$(sed -n 's/^[[:space:]]*AIOPS_CHECK|\([A-Z_]*\)\([|][0-9]*\)\{0,1\}[[:space:]]*$/\1\2/p' <<< "$facts")
case "$result" in
    READY\|*) actual_dbid=${result#*|}; [[ "$actual_dbid" =~ ^[1-9][0-9]{0,9}$ ]] || finish ORACLE_SOURCE_OS_AUTH ;;
    BACKUP_SOURCE_MISMATCH|BACKUP_VERSION_MISMATCH|ORACLE_ARCHIVELOG_REQUIRED|ORACLE_SPFILE_REQUIRED|ORACLE_PDB_IDENTITY_UNVERIFIED|ORACLE_PDB_LOCAL_UNDO_REQUIRED)
        finish "$result" ;;
    *) finish ORACLE_SOURCE_OS_AUTH ;;
esac
if [[ "$mode" == DISCOVER ]]; then
    if [[ -z "$manual_id" ]]; then
        printf '%s|%s|%s|DISCOVERED|%s|%s|%s|%s|%s\n' "$protocol" "$profile" "$run_id" \
            "$actual_dbid" "$expected_unique_name" "$ORACLE_SID" "$expected_pdb_dbid" "$expected_pdb_guid"
    else
        [[ "$expected_pdb_dbid" =~ ^[1-9][0-9]{0,9}$ && "$expected_pdb_guid" =~ ^[0-9A-F]{32}$ ]] || exit 64
        printf '{"profile":"%s","dbid":%s,"db_unique_name":"%s","oracle_sid":"%s","pdb_dbid":%s,"pdb_guid":"%s"}\n' \
            "$profile" "$actual_dbid" "$expected_unique_name" "$ORACLE_SID" "$expected_pdb_dbid" "$expected_pdb_guid"
    fi
    exit 0
fi
"""

_BACKUP_SHELL = r"""[[ -x "$ORACLE_HOME/bin/rman" ]] || finish ORACLE_SOURCE_TOOLS
[[ "$actual_dbid" == "$expected_dbid" ]] || finish BACKUP_SOURCE_MISMATCH
[[ "$(cd -P -- "$repo" && pwd -P)" == "$repo" && -w "$repo" && -x "$repo" ]] || finish BACKUP_STORAGE_UNAVAILABLE
[[ "$mode" != PRECHECK ]] || finish READY

rman() {
    printf '%s\n' "$1" | "$ORACLE_HOME/bin/rman" target '"/ as sysbackup"' nocatalog 2>&1
}

dir="$repo/aiops-$run_id"
mkdir -- "$dir" || finish BACKUP_STORAGE_UNAVAILABLE
tag="${run_id//-/}"
tag="AIOPS_${tag: -24}"
tag="${tag^^}"
command=$(cat <<'AIOPS_RMAN'
__BACKUP_RMAN__
AIOPS_RMAN
)
command="${command//$template_run_id/$run_id}"
command="${command//$template_tag/$tag}"
command="${command//__SOURCE_DBID__/$expected_dbid}"
out=$(rman "$command") || finish ORACLE_RMAN_FAILED
has_oracle_error "$out" && finish ORACLE_RMAN_FAILED

inventory=$(cat <<'AIOPS_INVENTORY'
__INVENTORY_SQL__
AIOPS_INVENTORY
)
inventory="${inventory//$template_run_id/$run_id}"
out=$(sql "$inventory") || finish ORACLE_RMAN_VALIDATION_FAILED
has_oracle_error "$out" && finish ORACLE_RMAN_VALIDATION_FAILED
sets=$(awk -F'|' '
    { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, "") }
    /^AIOPS_DATAFILES[|]YES$/ { coverage++ }
    /^AIOPS_SET[|][1-9][0-9]*[|][DIL][|](YES|NO)[|](YES|NO)[|](YES|NO)$/ {
        if ($3 == "L") archive=1
        if ($4 == "YES") control=1
        if ($5 == "YES") spfile=1
        if ($3 == "D" && $6 == "YES") data=1
        if (!seen[$2]++) keys=keys (keys ? ", " : "") $2
    }
    END { if (coverage != 1 || !archive || !control || !spfile || !data) exit 1; print keys }
' <<< "$out") || finish ORACLE_RMAN_VALIDATION_FAILED
shopt -s nullglob
pieces=("$dir"/*)
(( ${#pieces[@]} > 0 )) || finish ORACLE_RMAN_VALIDATION_FAILED
for piece in "${pieces[@]}"; do
    [[ ! -L "$piece" && -f "$piece" && -s "$piece" ]] || finish ORACLE_RMAN_VALIDATION_FAILED
done
validate=$(cat <<'AIOPS_VALIDATE'
RUN {
  SQL "__GUARD_SQL__";
  VALIDATE BACKUPSET __SET_IDS__;
}
EXIT;
AIOPS_VALIDATE
)
validate="${validate//__SOURCE_DBID__/$expected_dbid}"
out=$(rman "${validate/__SET_IDS__/$sets}") || finish ORACLE_RMAN_VALIDATION_FAILED
has_oracle_error "$out" && finish ORACLE_RMAN_VALIDATION_FAILED
IFS=',' read -r -a keys <<< "$sets"
[[ $(grep -c 'validation complete' <<< "$out") -ge ${#keys[@]} ]] || finish ORACLE_RMAN_VALIDATION_FAILED
# 内容摘要可在异机只读副本上重算；不能仅依赖长度和生产绝对路径。
manifest=$(cd -- "$dir" && sha256sum -- ./*) || finish ORACLE_RMAN_VALIDATION_FAILED
digest=$(sha256sum <<< "$manifest") || finish ORACLE_RMAN_VALIDATION_FAILED
finish VERIFIED "${digest%% *}"
"""
