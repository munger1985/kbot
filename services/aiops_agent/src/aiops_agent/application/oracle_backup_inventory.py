"""Oracle RMAN 备份集覆盖范围的只读目录查询。"""

from pathlib import PurePosixPath
import re

from aiops_agent.application.data_protection_backup import ORACLE_PDB_GUID, valid_oracle_pdb_name


def oracle_backup_inventory(
    directory: PurePosixPath, *, level: int | None = None, baseline: PurePosixPath | None = None,
    pdb_name: str | None = None, pdb_guid: str | None = None, remote_prefix: bool = False,
) -> str:
    # 目录来自产品参数和本次 UUID，插入 SQL 前仍严格检查。使用前缀等值而非 LIKE。
    if not re.fullmatch(r"(/[a-zA-Z0-9_.-]+)+", str(directory)) or ".." in directory.parts:
        raise ValueError("备份产物目录格式无效")
    prefix = f"{directory}{'-' if remote_prefix else '/'}"
    level_filter = {
        None: "s.backup_type='D'", 0: "s.backup_type in ('D','I') and s.incremental_level=0",
        1: "s.backup_type='I' and s.incremental_level=1",
    }[level]
    parent_filter = ""
    file_scope, backup_scope, outside_scope = "", "", ""
    if pdb_name is not None or pdb_guid is not None:
        if (level is not None or not pdb_name or not valid_oracle_pdb_name(pdb_name)
            or not pdb_guid or not re.fullmatch(ORACLE_PDB_GUID, pdb_guid)):
            raise ValueError("PDB 备份产物身份无效")
        guid = f"hextoraw('{pdb_guid}')"
        file_scope = f"f.con_id=(select con_id from v$pdbs where name='{pdb_name}' and guid={guid}) and "
        backup_scope = f"and d.guid={guid} and d.con_id=f.con_id"
        outside_scope = f"""and not exists (
          select 1 from v$backup_datafile d join v$backup_piece p
            on d.set_stamp=p.set_stamp and d.set_count=p.set_count
          where d.file#>0 and (d.guid is null or d.guid<>{guid})
            and p.status='A' and p.deleted='NO' and substr(p.handle, 1, length('{prefix}'))='{prefix}'
        )"""
    if baseline is not None:
        if level != 1 or not re.fullmatch(r"(/[a-zA-Z0-9_.-]+)+", str(baseline)) or ".." in baseline.parts:
            raise ValueError("增量基线目录格式无效")
        base = f"{baseline}/"
        # 累计 Level 1 必须从该 Level 0 的检查点开始，且属于同一文件与数据库 incarnation。
        parent_filter = f"""and exists (
              select 1 from v$backup_datafile b join v$backup_piece bp
                on b.set_stamp=bp.set_stamp and b.set_count=bp.set_count
              where b.incremental_level=0 and b.file#=d.file#
                and b.creation_change#=d.creation_change# and b.resetlogs_change#=d.resetlogs_change#
                and b.checkpoint_change#=d.incremental_change#
                and bp.status='A' and bp.deleted='NO' and substr(bp.handle, 1, length('{base}'))='{base}'
            )"""
    scn_query = ""
    if level == 1:
        scn_query = f"""
select 'AIOPS_RECOVERY_SCN|' || max(d.checkpoint_change#)
from v$backup_datafile d join v$backup_set s on d.set_stamp=s.set_stamp and d.set_count=s.set_count
join v$backup_piece p on s.set_stamp=p.set_stamp and s.set_count=p.set_count
where d.file#>0 and ({level_filter}) and p.status='A' and p.deleted='NO'
  and substr(p.handle, 1, length('{prefix}'))='{prefix}';"""
    query = f"""select distinct 'AIOPS_SET|' || s.recid || '|' || s.backup_type || '|' ||
       s.controlfile_included || '|' ||
       case when exists (select 1 from v$backup_spfile f where f.set_stamp=s.set_stamp and f.set_count=s.set_count)
            then 'YES' else 'NO' end || '|' ||
       case when exists (select 1 from v$backup_datafile d
                         where d.set_stamp=s.set_stamp and d.set_count=s.set_count and d.file#>0 and ({level_filter}))
            then 'YES' else 'NO' end
from v$backup_set s join v$backup_piece p on s.set_stamp=p.set_stamp and s.set_count=p.set_count
where p.status='A' and p.deleted='NO' and substr(p.handle, 1, length('{prefix}'))='{prefix}';
select 'AIOPS_DATAFILES|' || case
       when exists (select 1 from v$datafile f where {file_scope}f.file#>0)
        and not exists (
          select 1 from v$datafile f
          where {file_scope}not exists (
            select 1 from v$backup_datafile d
            join v$backup_set s on s.set_stamp=d.set_stamp and s.set_count=d.set_count
            join v$backup_piece p on p.set_stamp=s.set_stamp and p.set_count=s.set_count
            where d.file#=f.file# and d.creation_change#=f.creation_change# and ({level_filter})
              {backup_scope}
              and d.resetlogs_change#=(select resetlogs_change# from v$database)
              {parent_filter}
              and p.status='A' and p.deleted='NO' and substr(p.handle, 1, length('{prefix}'))='{prefix}'
          )
        ) {outside_scope} then 'YES' else 'NO' end from dual;{scn_query}"""
    # 可选子句为空时不能留下空行，否则 SQL*Plus 默认会提前结束当前语句。
    return "\n".join(line for line in query.splitlines() if line.strip())
