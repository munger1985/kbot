-- 用KBot应用Schema账号执行；只补全局模型管理权限及平台管理员角色映射。
-- 可重复执行，不创建用户、不重置密码、不改变业务App授权，不重跑初始化。
-- SQL Developer请使用“运行脚本”(F5)，SQL*Plus可直接执行本文件。
WHENEVER SQLERROR EXIT SQL.SQLCODE ROLLBACK

MERGE INTO KBOT_PERMISSION t
USING (
    SELECT 'platform:model_manage' AS permission_code,
           'platform' AS app_id,
           '管理全局 AI 模型' AS display_name
    FROM DUAL
) s
ON (t.PERMISSION_CODE = s.permission_code)
WHEN NOT MATCHED THEN
    INSERT (PERMISSION_CODE, APP_ID, DISPLAY_NAME)
    VALUES (s.permission_code, s.app_id, s.display_name);

MERGE INTO KBOT_APP_ROLE_PERMISSION t
USING (
    SELECT 'platform' AS app_id,
           'platform_admin' AS role_code,
           'platform:model_manage' AS permission_code
    FROM DUAL
) s
ON (
    t.APP_ID = s.app_id
    AND t.ROLE_CODE = s.role_code
    AND t.PERMISSION_CODE = s.permission_code
)
WHEN NOT MATCHED THEN
    INSERT (APP_ID, ROLE_CODE, PERMISSION_CODE)
    VALUES (s.app_id, s.role_code, s.permission_code);

COMMIT;

-- 正常情况下两项均为1。若角色不存在，前面的外键错误会停止并回滚，不创建替代管理员。
SELECT 'PERMISSION' AS item, COUNT(*) AS cnt
FROM KBOT_PERMISSION
WHERE APP_ID = 'platform'
  AND PERMISSION_CODE = 'platform:model_manage'
UNION ALL
SELECT 'ROLE_PERMISSION', COUNT(*)
FROM KBOT_APP_ROLE_PERMISSION
WHERE APP_ID = 'platform'
  AND ROLE_CODE = 'platform_admin'
  AND PERMISSION_CODE = 'platform:model_manage';
