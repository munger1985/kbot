"""选定远程全备的本机恢复。仅由 LocalDrillBackend 在隔离核验之后调用。"""

import asyncio
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
import secrets
import re
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import aiomysql

from aiops_agent.adapters import backup_media as media
from aiops_agent.adapters.native_drill import (
    _Oracle, _PostgreSQL, _MySQL, _executable, _start_local, _known_failure, _check_stage_space,
)
from aiops_agent.application.data_protection_backup import valid_oracle_pdb_name
from aiops_agent.application.data_protection_execution import DrillRejected, DrillVerification, FILE_BACKUP_REFERENCE
from aiops_agent.application.data_protection_restore import RestoreStep


def _metadata(artifact, tool):
    data = artifact.media
    if (artifact.kind != "FULL" or artifact.dependencies or not artifact.checksum_verified
        or not re.fullmatch(FILE_BACKUP_REFERENCE, artifact.reference)
        or not data or data.get("format") != tool or not artifact.size_bytes
        or not re.fullmatch("[0-9a-f]{64}", artifact.fingerprint or "")):
        raise DrillRejected("缺少匹配的完整备份清单", code="BACKUP_UNAVAILABLE")
    return data


class RemoteOracle(_Oracle):
    async def media(self, artifact, run_id, read_only_mount):
        metadata = _metadata(artifact, "RMAN_REMOTE")
        source = metadata["identity"]
        if (not source.get("dbid") or not source.get("db_unique_name")
            or source["db_unique_name"].upper() == self.config.auxiliary_database
            or source.get("pdb_name") and not valid_oracle_pdb_name(source["pdb_name"])):
            raise ValueError("辅助库与源库身份不独立或绑定 PDB 无效")
        pieces = metadata["pieces"]
        if not artifact.minimum_scn or not metadata.get("digests") or sum(size for _, size in pieces) != artifact.size_bytes:
            raise ValueError("缺少源端备份片内容摘要")
        actual = await asyncio.to_thread(media.piece_digests, self.site.backup_root, artifact.reference, pieces)
        if actual != metadata["digests"]:
            raise ValueError("备份片摘要不符")
        stage = self.site.root / f"aiops-{run_id}"
        _check_stage_space(stage, self.site.data, artifact.size_bytes, self.config.required_free_bytes)
        return stage, actual

    def invocation(self, verified):
        stage, _ = verified
        name = self.config.auxiliary_database
        if not re.fullmatch(r"(/[a-zA-Z0-9_.-]+)+", str(stage)) or not re.fullmatch("[A-Z][A-Z0-9_]{0,7}", name):
            raise DrillRejected("辅助实例或专属工作路径不合法")
        command = f"DUPLICATE DATABASE TO {name} BACKUP LOCATION '{stage}' NOOPEN;\nEXIT;\n"
        return SimpleNamespace(steps=(RestoreStep(("auxiliary",), command),))

    async def restore(self, invocation, verified, request):
        stage, hashes = verified

        def copy():
            stage.mkdir(mode=0o700)
            for name, expected in hashes.items():
                with media.checked(self.site.backup_root / name).open("rb") as src, (stage / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                with (stage / name).open("rb") as staged:
                    if file_digest(staged, "sha256").hexdigest() != expected:
                        raise ValueError("工作副本摘要不符")

        await asyncio.to_thread(copy)
        await self.checkpoint("工作副本复核")
        result = await super().restore(invocation, SimpleNamespace(staging_directory=None), request)
        if not result.database_verified:
            return result
        # 仅在已确认辅助实例及全部文件路径后，才可结束本次演练实例。
        try:
            await self.checkpoint("数据库与业务对象核验")
            if not request.backup.minimum_scn or int(result.recovery_coordinate.split(":")[0]) < request.backup.minimum_scn:
                return _known_failure(monotonic())
            identity = request.backup.media["identity"]
            rows = await self._sql("select 'DRILL|'||dbid from v$database;")
            if len(rows) != 1 or not re.fullmatch(r"DRILL\|[1-9][0-9]*", rows[0]) or rows[0] == "DRILL|" + identity["dbid"]:
                return _known_failure(monotonic())
            pdb = identity.get("pdb_name")
            select_container = ""
            if pdb:
                if not valid_oracle_pdb_name(pdb):
                    return _known_failure(monotonic())
                modes = await self._sql(f"select 'DRILL|'||open_mode from v$pdbs where name='{pdb}' and con_id>2;")
                if modes == ["DRILL|MOUNTED"]:
                    await self._sql(f"alter pluggable database {pdb} open restricted;")
                elif modes not in (["DRILL|READ WRITE"], ["DRILL|READ ONLY"]):
                    return _known_failure(monotonic())
                select_container = f"alter session set container={pdb};\n"
            for label in self.config.verification_objects:
                owner, table = label.upper().split(".")
                minimum = self.minimum_rows(label)
                assertion = (f"select 'DRILL|'||count(*) from {owner}.{table} where rownum<={minimum};"
                             if minimum else "")
                rows = await self._sql(
                    select_container + "select 'DRILL|'||count(*) from dba_tables "
                    f"where owner='{owner}' and table_name='{table}';\n"
                    + assertion
                )
                if rows != ["DRILL|1"] + ([f"DRILL|{minimum}"] if minimum else []):
                    return _known_failure(monotonic())
            return result
        finally:
            await self._sql(
                "declare n number; begin select count(*) into n from v$database d cross join v$instance i "
                f"where upper(d.db_unique_name)='{self.config.auxiliary_database}' "
                f"and upper(i.instance_name)='{self.config.oracle_sid.upper()}' "
                f"and d.resetlogs_change#={int(result.recovery_coordinate.split(':')[0])}; "
                "if n <> 1 then raise_application_error(-20001,'Unexpected auxiliary'); end if; end;\n/\n"
                "shutdown immediate"
            )
            self.stopped = True


class RemotePostgres(_PostgreSQL):
    async def inspect(self):
        installation = Path(self.config.postgres_bin)
        versions = []
        for name in ("postgres", "pg_verifybackup", "pg_controldata"):
            code, out = await self.run(_executable(installation / name), ("--version",))
            if code or not re.search(rf"\(PostgreSQL\) {re.escape(self.db_version)}\.", out):
                raise DrillRejected("PostgreSQL 工具与备份版本不匹配")
            versions.append(out.strip())
        return tuple(versions)

    async def media(self, artifact, run_id, read_only_mount):
        info = _metadata(artifact, "PG_BASEBACKUP")
        root = self.site.backup_root / artifact.reference / "base"
        await asyncio.to_thread(media.check_tree, root)
        if (info["identity"]["system_identifier"] != self.config.system_identifier
            or await asyncio.to_thread(media.digest, root / "backup_manifest") != artifact.fingerprint):
            raise ValueError("实例或清单不符")
        tools = Path(self.config.postgres_bin)
        rc, _ = await self.run(str(tools / "pg_verifybackup"), (str(root),), capture=False)
        status, control = await self.run(str(tools / "pg_controldata"), (str(root),))
        expected = re.escape(self.config.system_identifier)
        if rc or status or not re.search(rf"(?m)^Database system identifier:\s*{expected}\s*$", control):
            raise ValueError("物理全备原生校验失败")
        if any((root / name).exists() for name in ("standby.signal", "recovery.signal", "postmaster.pid")):
            raise ValueError("发现未授权的启动状态")
        if shutil.disk_usage(self.site.data).free < artifact.size_bytes + self.config.required_free_bytes:
            raise ValueError("恢复空间不足")
        return root

    def invocation(self, root):
        return _executable(Path(self.config.postgres_bin) / "postgres")

    async def restore(self, invocation, root, request):
        start = monotonic()
        data, run = self.site.data, self.site.root / "run"
        if any(data.iterdir()) or any(run.iterdir()):
            raise DrillRejected("演练目录已被占用", code="NOT_EMPTY")
        def copy_exclusive(source, destination):
            with media.checked(Path(source)).open("rb") as src, Path(destination).open("xb") as dst:
                shutil.copyfileobj(src, dst)

        await asyncio.to_thread(shutil.copytree, root, data, dirs_exist_ok=True, copy_function=copy_exclusive)
        status, _ = await self.run(str(Path(self.config.postgres_bin) / "pg_verifybackup"), (str(data),), capture=False)
        with (data / "backup_manifest").open("rb") as stream:
            copied = await asyncio.to_thread(file_digest, stream, "sha256")
        if status or copied.hexdigest() != request.backup.fingerprint:
            return _known_failure(start)
        (data / "postgresql.auto.conf").write_text("", encoding="ascii")
        (run / "pg_hba.conf").write_text("local all all scram-sha-256\n", encoding="ascii")
        config = run / "postgresql.conf"
        config.write_text(
            f"listen_addresses=''\nunix_socket_directories='{run}'\nhba_file='{run}/pg_hba.conf'\n"
            "archive_mode=off\nmax_logical_replication_workers=0\nshared_preload_libraries=''\n"
            "session_preload_libraries=''\nlocal_preload_libraries=''\n",
            encoding="ascii",
        )
        socket = run / ".s.PGSQL.5432"
        await self.checkpoint("启动独立实例")
        async with _start_local(invocation, ("-D", str(data), "-c", f"config_file={config}"), socket):
            await self.checkpoint("数据库与业务对象核验")
            results = await self._verify(socket, request)
            verified = datetime.now(UTC)
        if results is None:
            return _known_failure(start)
        facts, _, checked, seconds = results
        expected = request.backup.end_lsn
        if not expected or int(facts["timeline"]) != request.backup.wal_timeline:
            return _known_failure(start)
        high, low = (int(value, 16) for value in facts["lsn"].split("/"))
        if (high << 32) + low < expected:
            return _known_failure(start)
        # 只报告清单中的来源 WAL 上界，不把演练机启动后产生的 WAL 当成来源恢复坐标。
        boundary = f"{facts['timeline']}:{expected >> 32:X}/{expected & 0xFFFFFFFF:X}"
        return DrillVerification(True, verified, boundary, None,
                                 recovery_coordinate_kind="TIMELINE_LSN", restore_seconds=int(checked - start),
                                 verification_seconds=seconds)


class RemoteMySQL(_MySQL):
    async def inspect(self):
        c = self.config
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,31}", self.credential.username) or (
            self.credential.username.lower() == "root" or c.verification_database.lower() in
            {"mysql", "performance_schema", "information_schema", "sys"}
        ):
            raise DrillRejected("需要专用验证账号和业务库")
        versions = []
        for executable in (c.mysqld_executable, c.executable):
            code, out = await self.run(_executable(executable), ("--no-defaults", "--version"))
            if code or "mariadb" in out.lower() or not re.search(rf"(Ver|Distrib)\s+{re.escape(self.db_version)}\.", out):
                raise DrillRejected("MySQL 演练工具版本不符")
            versions.append(out.strip())
        return tuple(versions)

    async def media(self, artifact, run_id, read_only_mount):
        metadata = _metadata(artifact, "MYSQLDUMP")
        path = self.site.backup_root / artifact.reference / "database.sql"
        db = self.config.verification_database
        if (not metadata.get("objects") or metadata["database"] != db or any(obj.split(".")[0] != db for obj in self.config.verification_objects)
            or media.checked(path).stat().st_size != artifact.size_bytes
            or await asyncio.to_thread(media.digest, path) != artifact.fingerprint):
            raise ValueError("导出库或摘要不符")
        return path

    def invocation(self, path):
        run = self.site.root / "run"
        socket = run / "mysqld.sock"
        args = (
            "--no-defaults", f"--datadir={self.site.data}", f"--socket={socket}",
            f"--pid-file={run / 'mysqld.pid'}", "--skip-networking", "--event-scheduler=DISABLED",
            "--skip-log-bin", "--local-infile=OFF", "--secure-file-priv=NULL", f"--server-id={self.config.server_id}",
            *(("--skip-replica-start", "--mysqlx=OFF", "--persisted-globals-load=OFF")
              if self.db_version == "8.4" else ("--skip-slave-start",)),
        )
        return args, socket

    async def _import(self, path, socket, admin_secret):
        # 初始化后的本地管理员仅在私有 socket 内创建验证身份，验证身份只读业务库。
        c = self.config
        db = c.verification_database
        connection = await aiomysql.connect(unix_socket=str(socket), user="root", password="", autocommit=True)
        try:
            async with connection.cursor() as cursor:
                await cursor.execute("SELECT @@datadir, @@skip_networking, @@server_id")
                data, disabled, server = await cursor.fetchone()
                if data.rstrip("/") != str(self.site.data) or not disabled or server != c.server_id:
                    raise DrillRejected("一次性实例身份不匹配")
                await cursor.execute("ALTER USER 'root'@'localhost' IDENTIFIED BY %s", (admin_secret,))
                await cursor.execute("CREATE USER %s@'localhost' IDENTIFIED BY %s",
                                     (self.credential.username, self.credential.password))
                await cursor.execute(f"GRANT SELECT ON `{db}`.* TO %s@'localhost'",
                                     (self.credential.username,))
        finally:
            connection.close()
        with TemporaryDirectory(dir=socket.parent) as temp, media.checked(path).open("rb") as stream:
            defaults = Path(temp) / "local.cnf"
            defaults.write_text(f"[client]\npassword={admin_secret}\n", encoding="ascii")
            defaults.chmod(0o600)
            process = await asyncio.create_subprocess_exec(
                c.executable, f"--defaults-file={defaults}", "--protocol=SOCKET", f"--socket={socket}",
                "--user=root", "--binary-mode", "--local-infile=0", "--batch",
                stdin=stream, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(socket.parent)},
            )
            try:
                return await process.wait()
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()

    async def restore(self, invocation, path, request):
        start = monotonic()
        args, socket = invocation
        server = self.config.mysqld_executable
        code, _ = await self.run(server, ("--no-defaults", "--initialize-insecure",
                                          f"--datadir={self.site.data}"), capture=False)
        if code:
            return _known_failure(start)
        await self.checkpoint("启动独立实例")
        async with _start_local(server, args, socket):
            admin_secret = secrets.token_urlsafe(36)
            await self.checkpoint("导入备份集")
            if await self._import(path, socket, admin_secret):
                return _known_failure(start)
            await self.checkpoint("数据库与业务对象核验")
            connection = await aiomysql.connect(unix_socket=str(socket), user="root", password=admin_secret, autocommit=True)
            try:
                async with connection.cursor() as cursor:
                    await cursor.execute(media.mysql_inventory_query(self.config.verification_database))
                    if media.mysql_inventory(await cursor.fetchall()) != request.backup.media["objects"]:
                        return _known_failure(start)
            finally:
                connection.close()
            value = request.backup.fingerprint
            checked = await self._verify(socket, ("DUMP_SHA256", value, None))
            verified = datetime.now(UTC)
        if not checked:
            return _known_failure(start)
        return DrillVerification(True, verified, value, None, recovery_coordinate_kind="DUMP_SHA256",
                                 restore_seconds=int(monotonic() - start))


ENGINES = {"RMAN_REMOTE": RemoteOracle, "PG_BASEBACKUP": RemotePostgres, "MYSQLDUMP": RemoteMySQL}
