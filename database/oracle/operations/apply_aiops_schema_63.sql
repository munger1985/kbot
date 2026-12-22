-- 在备份后的停写窗口执行。新增两列可空的业务恢复目标，不回填旧库级设置。
WHENEVER SQLERROR EXIT SQL.SQLCODE ROLLBACK
DECLARE
    l_component VARCHAR2(64);
    l_version NUMBER;
    l_contract VARCHAR2(64);
BEGIN
    SELECT COMPONENT, SCHEMA_VERSION, CONTRACT_VERSION INTO l_component, l_version, l_contract
    FROM KBOT_V_OPS_SCHEMA_VERSION;
    IF l_component <> 'AIOPS' OR l_version <> 62 OR l_contract <> 'aiops-oracle-v62-single-file-upload' THEN
        RAISE_APPLICATION_ERROR(-20063, '业务恢复目标升级只适用于 AIOps Schema 62');
    END IF;
END;
/

ALTER TABLE KBOT_OPS_BUSINESS_SYSTEM ADD (
    RTO_SECONDS NUMBER(9,0),
    RPO_SECONDS NUMBER(9,0)
);

CREATE OR REPLACE VIEW KBOT_V_OPS_SCHEMA_VERSION AS
SELECT 'AIOPS' AS COMPONENT,
       63 AS SCHEMA_VERSION,
       'aiops-oracle-v63-business-recovery-objectives' AS CONTRACT_VERSION
FROM DUAL;
