-- 升级前备份恢复档案并停止写入。仅删除档案中的旧目标，不删除演练实测值。
WHENEVER SQLERROR EXIT SQL.SQLCODE ROLLBACK
DECLARE
    l_component VARCHAR2(64);
    l_version NUMBER;
    l_contract VARCHAR2(64);
BEGIN
    SELECT COMPONENT, SCHEMA_VERSION, CONTRACT_VERSION INTO l_component, l_version, l_contract
    FROM KBOT_V_OPS_SCHEMA_VERSION;
    IF l_component <> 'AIOPS' OR l_version <> 63 OR l_contract <> 'aiops-oracle-v63-business-recovery-objectives' THEN
        RAISE_APPLICATION_ERROR(-20064, '退役恢复档案目标列只适用于 AIOps Schema 63');
    END IF;
END;
/

ALTER TABLE KBOT_OPS_RECOVERY_PROFILE DROP (RTO_SECONDS, RPO_SECONDS);

CREATE OR REPLACE VIEW KBOT_V_OPS_SCHEMA_VERSION AS
SELECT 'AIOPS' AS COMPONENT,
       64 AS SCHEMA_VERSION,
       'aiops-oracle-v64-single-recovery-objectives' AS CONTRACT_VERSION
FROM DUAL;
