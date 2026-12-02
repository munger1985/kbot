(() => {
  "use strict";
  const messages = new Map([
    ["#unbound", "企业账号尚未绑定 KBot，请联系管理员。"],
    ["#disabled", "KBot 账号不存在或已停用，请联系管理员。"],
    ["#unavailable", "企业身份服务暂不可用，请稍后从门户重试。"],
    ["#failed", "企业登录已失效，请从门户重新进入。"],
  ]);
  const showError = (message) => {
    document.getElementById("oidc-status").textContent = message;
    document.getElementById("oidc-local-login").hidden = false;
  };
  if (location.hash) {
    showError(messages.get(location.hash) || messages.get("#failed"));
    return;
  }
  void KBotPlatformSession.redeemOidc()
    .then(() => location.replace("/ui/index.html"))
    .catch((error) => showError(error.message));
})();
