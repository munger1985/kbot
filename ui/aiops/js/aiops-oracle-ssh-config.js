(function () {
'use strict'
// 主机资源维护 SSH；Oracle 备份只引用登记项，不接收私钥。
const json = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
const sshTestMessages = {
  CONNECTED: 'SSH 可达',
  HOST_KEY_CHANGED: 'SSH 主机指纹已变化，连接已拒绝。',
  AUTH_FAILED: '登录失败：请检查专用用户名、私钥和服务器端的客户端公钥授权。',
  UNREACHABLE: '无法连接 SSH：请检查主机地址、端口、网络及 SSH 服务。',
  TIMEOUT: '连接超时：请检查 SSH 服务与网络后重试。',
  UNAVAILABLE: '无法进行测试：请联系管理员检查 AIOps 的 SSH 客户端。',
}

function showSshTestToast(dialog, message) {
  dialog.querySelector(':scope > .ops-toast')?.remove()
  globalThis.KBotAIOpsShell.toast(message, dialog)
}

function configDialog(title, resource, content) {
  const dialog = document.createElement('dialog')
  dialog.className = 'admin-drawer admin-drawer-sectioned resource-config-drawer oracle-ssh-config'
  dialog.setAttribute('aria-labelledby', 'ssh-config-title')
  dialog.innerHTML = '<header class="admin-drawer-header"><div><h2 id="ssh-config-title"></h2><p data-name></p></div><button type="button" class="icon-button" aria-label="关闭" data-close>×</button></header>'
    + '<form class="resource-drawer-form"><div class="admin-drawer-body resource-drawer-body"><p data-status role="status">正在读取配置…</p>'
    + '<fieldset disabled hidden>' + content + '</fieldset><p data-error role="alert" hidden></p></div>'
    + '<footer class="admin-drawer-footer"><button type="button" class="secondary-button" data-retry hidden>重新读取</button><button type="submit" class="primary-button" disabled>保存配置</button></footer></form>'
  const el = key => dialog.querySelector('[data-' + key + ']')
  dialog.querySelector('h2').textContent = title
  el('name').textContent = resource.display_name
  const form = dialog.querySelector('form'), fieldset = form.querySelector('fieldset'), save = form.querySelector('[type=submit]')
  let busy = false
  function lock(value) {
    busy = value; el('close').disabled = value; el('retry').disabled = value
    fieldset.disabled = value; save.disabled = value || fieldset.hidden
  }
  function error(message) {
    el('error').textContent = message
    el('error').hidden = !message
  }
  el('close').onclick = () => { if (!busy) dialog.close() }
  dialog.oncancel = event => { if (busy) event.preventDefault() }
  dialog.addEventListener('close', () => {
    if (form.elements.private_key) form.elements.private_key.value = ''
    dialog.remove()
  }, { once: true })
  document.body.append(dialog)
  dialog.showModal()
  return {dialog, el, form, fields:form.elements, fieldset, save, lock, error}
}

async function openHostSshConfig(resource, request, onSaved) {
  const path = '/managed-resources/' + encodeURIComponent(resource.resource_id) + '/ssh'
  const {dialog, el, form, fields, fieldset, lock, error} = configDialog('主机 SSH 配置', resource,
    '<legend>SSH（可选）</legend><p>可按用途登记多套专用身份。目前仅 Oracle 备份使用；登记不会连接主机或启用任务。</p>'
    + '<label>SSH 配置 <select name="profile"></select></label>'
    + '<label>配置名称 <input name="display_name" maxlength="96" required placeholder="例如：订单库备份"></label>'
    + '<div class="editor-grid"><label>SSH 地址 <input name="ssh_host" required placeholder="主机名或 IP"></label>'
    + '<label>SSH 端口 <input name="ssh_port" type="number" min="1" max="65535" placeholder="留空默认为 22"></label></div>'
    + '<p data-fingerprint hidden></p>'
    + '<label>SSH 专用用户名 <input name="username" required pattern="[a-zA-Z_][a-zA-Z0-9_.\\-]{0,63}" autocomplete="off"></label>'
    + '<label>OpenSSH 私钥 <textarea name="private_key" required rows="4" maxlength="16384" autocomplete="off" spellcheck="false"></textarea></label>'
    + '<div class="ssh-connection-test"><button type="button" class="secondary-button" data-ssh-test disabled>测试连接</button>'
    + '<button type="button" class="secondary-button" data-key-preview hidden>查看新指纹</button></div>'
    + '<section class="ssh-key-review" data-key-review hidden aria-labelledby="ssh-key-review-title">'
    + '<h3 id="ssh-key-review-title">更换主机指纹</h3><dl><div><dt>原可信指纹</dt><dd data-old-key></dd></div>'
    + '<div><dt>检测到的新指纹</dt><dd data-new-key></dd></div></dl>'
    + '<p>请核对这是已知的主机重装或换钥。更换后，关联的 Oracle 备份计划需重新预检启用。</p>'
    + '<label class="ssh-key-consent"><input name="confirm_host_key" type="checkbox">我确认这是预期的主机变更</label>'
    + '<div class="ssh-connection-test"><button type="button" class="secondary-button" data-key-cancel>取消</button>'
    + '<button type="button" class="primary-button" data-key-replace disabled>确认更换主机指纹</button></div></section>'
    + '<p>使用非 root 专用账号。私钥加密保存，不回显。首次连接成功后自动记录主机指纹。</p>'
    + '<p>改动主机地址或端口将影响该主机的绑定；更换已绑定的身份后，需到 Oracle 配置中重新选择并预检启用。</p>')
  let catalog, dirty = false, mismatch = false, rotation
  const test = el('ssh-test')
  const previewButton = el('key-preview'), replaceButton = el('key-replace')
  const selected = () => catalog?.profiles.find(item => item.profile_id === fields.profile.value)
  const profileRef = profile => ({ profile_id: profile.profile_id, expected_revision: profile.revision })
  function clearRotation() {
    rotation = undefined
    fields.confirm_host_key.checked = false
  }
  function updateTest() {
    test.disabled = fieldset.disabled || dirty || !selected()?.endpoint_current
    test.title = dirty || !selected()?.endpoint_current ? '保存 SSH 配置后可测试连接' : ''
    previewButton.hidden = !mismatch || dirty
    previewButton.disabled = test.disabled
    el('key-review').hidden = !rotation
    replaceButton.disabled = test.disabled || !rotation || !fields.confirm_host_key.checked
  }
  function showFingerprint() {
    const profile = selected()
    el('fingerprint').hidden = !profile
    el('fingerprint').textContent = profile?.fingerprint ? '已记录指纹：' + profile.fingerprint : '尚无主机指纹'
  }
  function fill() {
    const profile = selected()
    fields.display_name.value = profile?.display_name || ''
    fields.ssh_host.value = catalog?.endpoint?.ssh_host || ''
    fields.ssh_port.value = catalog?.endpoint?.ssh_port || ''
    fields.username.value = profile?.username || ''
    fields.private_key.value = ''
    showFingerprint()
    dirty = false
    mismatch = false
    clearRotation()
    updateTest()
  }
  function render(value, profileId) {
    catalog = value
    fields.profile.replaceChildren(new Option('新增 SSH 身份', ''), ...catalog.profiles.map(item => new Option(item.display_name + ' · ' + item.username, item.profile_id)))
    fields.profile.value = profileId ?? (catalog.profiles.length === 1 ? catalog.profiles[0].profile_id : '')
    fill()
  }
  async function load() {
    lock(true); error(''); el('status').hidden = false; el('retry').hidden = true; fieldset.hidden = true
    try {
      render(await request(path)); fieldset.hidden = false
    } catch (cause) {
      error(cause?.status === 403 ? '只有主机技术责任组的有效成员可以管理 SSH。' : '未能读取主机 SSH 配置。')
      el('retry').hidden = cause?.status === 403
    } finally { el('status').hidden = true; lock(false); updateTest() }
  }
  el('retry').onclick = load
  fields.profile.onchange = () => { error(''); fill() }
  form.addEventListener('input', event => {
    if (event.target === fields.profile) return
    if (event.target === fields.confirm_host_key) { updateTest(); return }
    dirty = true
    mismatch = false
    clearRotation()
    updateTest()
  })
  test.onclick = async () => {
    const profile = selected()
    if (test.disabled || !profile?.endpoint_current) return
    clearRotation(); mismatch = false
    lock(true); updateTest(); error('')
    test.textContent = '测试中…'
    try {
      const {status, fingerprint} = await request(path + '/test-connection', json('POST', profileRef(profile)))
      mismatch = status === 'HOST_KEY_CHANGED' && Boolean(profile.fingerprint)
      if (status === 'CONNECTED' && fingerprint) {
        catalog.profiles.forEach(item => { item.fingerprint = fingerprint })
        showFingerprint()
      }
      showSshTestToast(dialog, sshTestMessages[status] || '无法读取测试结果，请重试。', status !== 'CONNECTED')
    } catch (cause) {
      showSshTestToast(dialog, cause?.status === 403 ? '当前账号没有测试此主机 SSH 的权限。'
        : cause?.status === 404 || cause?.status === 409 ? '配置已变更，请重新读取后测试。'
        : '未能完成 SSH 测试，请重试。', true)
      el('retry').hidden = ![404, 409].includes(cause?.status)
    } finally {
      test.textContent = '测试连接'
      lock(false); updateTest()
    }
  }
  function rotationError(cause) {
    const code = cause?.code || cause?.payload?.code || cause?.payload?.detail?.code
    const message = code === 'OPS_SSH_HOST_BACKUP_RUNNING' ? '此主机仍有备份运行，请待任务结束后再更换指纹。'
      : cause?.status === 403 ? '当前账号没有更换此主机指纹的权限。'
      : cause?.status === 409 ? '指纹或配置已变化，请重新测试并核对。'
      : '无法读取或确认新指纹，请检查 SSH 服务后重试。'
    showSshTestToast(dialog, message, true)
  }
  previewButton.onclick = async () => {
    const profile = selected()
    if (!profile || previewButton.disabled || !mismatch) return
    clearRotation()
    lock(true); updateTest(); error('')
    try {
      rotation = await request(path + '/host-key-preview', json('POST', profileRef(profile)))
      el('old-key').textContent = rotation.previous_fingerprint
      el('new-key').textContent = rotation.observed_fingerprint
    } catch (cause) {
      rotationError(cause)
    } finally { lock(false); updateTest() }
  }
  el('key-cancel').onclick = () => { clearRotation(); updateTest(); previewButton.focus() }
  replaceButton.onclick = async () => {
    const profile = selected()
    if (!profile || !rotation || replaceButton.disabled) return
    lock(true); updateTest(); error('')
    try {
      const {status, fingerprint} = await request(path + '/host-key-replacement', json('POST', {
        ...profileRef(profile), ...rotation, confirmed_change: true,
      }))
      if (status !== 'CONNECTED' || !fingerprint) {
        showSshTestToast(dialog, sshTestMessages[status] || '无法确认新指纹。', true)
        clearRotation()
        return
      }
      catalog.profiles.forEach(item => { item.fingerprint = fingerprint })
      showFingerprint()
      mismatch = false
      clearRotation()
      showSshTestToast(dialog, '主机指纹已更新。关联的 Oracle 备份需重新预检启用。', false)
    } catch (cause) {
      clearRotation()
      rotationError(cause)
    } finally { lock(false); updateTest() }
  }
  form.onsubmit = async event => {
    event.preventDefault()
    const profile = selected()
    const body = Object.fromEntries(['display_name','ssh_host','username','private_key'].map(key => [key, fields[key].value.trim()]))
    if (Object.values(body).some(value => !value) || body.username === 'root') {
      error('请完整填写 SSH 配置，并使用非 root 账号。'); return
    }
    body.ssh_port = Number(fields.ssh_port.value || 22)
    body.expected_resource_version = catalog.resource_row_version
    if (profile) Object.assign(body, {profile_id:profile.profile_id, expected_revision:profile.revision})
    fields.private_key.value = ''
    lock(true); error('')
    try {
      const updated = await request(path, json('PUT', body))
      const newProfileId = profile?.profile_id
        ?? updated.profiles.find(item => !catalog.profiles.some(prior => prior.profile_id === item.profile_id))?.profile_id
      render(updated, newProfileId)
      onSaved(updated)
    } catch (cause) {
      error(cause?.status === 409 ? '配置已被修改，请重新读取。'
        : cause?.status === 422 ? '请核对 SSH 地址、端口、非 root 用户名和 OpenSSH 私钥。'
        : cause?.status === 403 ? '当前账号没有管理此主机 SSH 的权限。' : '未能保存 SSH 配置，请重试。')
      el('retry').hidden = cause?.status !== 409
    } finally { lock(false); updateTest() }
  }
  await load()
}

async function openOracleSshConfig(resource, request, onSaved) {
  const path = '/data-protection/resources/' + encodeURIComponent(resource.resource_id)
  const {dialog, el, form, fields, fieldset, save, lock, error} = configDialog('Oracle SSH 备份配置', resource,
    '<legend>Oracle 备份</legend><label>SSH 主机与身份 <select name="binding" required></select></label>'
    + '<p data-topology hidden></p><p data-fingerprint hidden></p>'
    + '<label data-scope>备份范围 <select name="scope"><option value="PDB">仅绑定的 PDB</option><option value="DATABASE">整库（包含其他 PDB）</option></select></label><p data-cdb hidden>备份范围：整库</p>'
    + '<label>Oracle SID（选填） <input name="sid" placeholder="默认使用执行环境的 ORACLE_SID" pattern="[A-Za-z][A-Za-z0-9_]{0,63}"></label>'
    + '<label>备份目录 <input name="directory" required maxlength="512" placeholder="/srv/backups/database"></label>'
    + '<label>备份并行度 <input name="parallelism" type="number" min="1" max="32" required></label>'
    + '<p>SSH 身份在「系统构成 → 主机 → 配置 SSH」中维护。保存后在数据保护预检并启用。</p>'
    + '<p data-impact hidden>提交变更会暂停受影响的调度或取消预检。</p>')
  let view, choices = []
  const current = () => choices[Number(fields.binding.value) - 1]
  function showChoice() {
    const selected = current()
    el('fingerprint').hidden = !selected
    const fingerprint = selected?.host?.fingerprint || selected?.profile?.fingerprint
    el('fingerprint').textContent = fingerprint ? '已记录指纹：' + fingerprint
      : '尚无主机指纹，首次连接成功后自动记录。'
    save.disabled = !selected || fieldset.disabled || fieldset.hidden
  }
  async function load() {
    view = undefined; choices = []
    lock(true); fieldset.hidden = true; error('')
    el('status').hidden = false; el('retry').hidden = true
    try {
      const plan = await request(path)
      if (!plan.can_edit_backup || !plan.oracle_source_backup_available) {
        error('当前数据库不支持 Oracle SSH 备份，或你不是该 Target 责任组成员。'); return
      }
      const catalog = await request(path + '/oracle-ssh')
      view = plan
      const settings = plan.settings, existing = settings.backup_execution || {}
      choices = catalog.candidates.flatMap(candidate => {
        const hosts = catalog.hosts.filter(host => host.host_resource_id === candidate.host_resource_id)
        const registered = hosts.flatMap(host => catalog.identities
          .filter(identity => identity.host_id === host.host_id)
          .map(identity => ({candidate, host, identity})))
        const fresh = (candidate.ssh_profiles || [])
          .filter(profile => !registered.some(({host}) => host.profile_id === profile.profile_id && host.profile_revision === profile.revision))
          .map(profile => ({candidate, profile}))
        return [...registered, ...fresh]
      })
      fields.binding.replaceChildren(new Option('选择已登记的宿主机和身份', ''), ...choices.map(({candidate, host, identity, profile}, i) =>
        new Option(candidate.display_name + ' · ' + (identity || profile).display_name + ' · ' + (identity || profile).username, String(i + 1))))
      const matched = choices.findIndex(item => item.host?.host_id === existing.ssh_host_id && item.identity?.identity_id === existing.ssh_identity_id && item.identity)
      fields.binding.value = matched >= 0 ? String(matched + 1) : choices.length === 1 ? '1' : ''
      const text = catalog.topology_truncated ? '无法确定宿主机，请检查已保存的「运行于」关系。'
        : !catalog.candidates.length ? '此数据库未绑定宿主机。请先配置并保存「运行于」关系。'
        : !choices.length ? '没有可用的主机 SSH 身份。请在绑定的宿主机中登记 SSH，或联系主机技术责任组。' : ''
      el('topology').textContent = text; el('topology').hidden = !text
      fields.directory.value = settings.backup_directory || ''
      fields.sid.value = existing.oracle_sid || ''
      fields.parallelism.value = settings.backup_parallelism ?? 1
      fields.scope.value = settings.oracle_backup_scope ?? 'PDB'
      const pdb = plan.oracle_container_scope === 'PDB'
      el('scope').hidden = !pdb; el('cdb').hidden = pdb
      fields.scope.options[0].textContent = ['仅绑定的 PDB', plan.oracle_pdb_name].filter(Boolean).join(' · ')
      el('impact').hidden = !(plan.next_backup_at || plan.next_drill_at
        || plan.backup_preflight_status === 'PENDING' || plan.drill_preflight_status === 'PENDING')
      save.textContent = el('impact').hidden ? '保存配置' : '保存配置并暂停受影响的调度'
      fieldset.hidden = false
    } catch {
      error('无法读取备份配置，请重试。'); el('retry').hidden = false
    } finally { el('status').hidden = true; lock(false); showChoice() }
  }
  fields.binding.onchange = showChoice
  el('retry').onclick = load
  form.onsubmit = async event => {
    event.preventDefault()
    const selected = current()
    if (!selected || !view || fieldset.disabled) return
    const directory = fields.directory.value.trim().replace(/\/+$/, '')
    if (!/^(\/[A-Za-z0-9_.-]+)+$/.test(directory) || directory.split('/').some(part => part === '.' || part === '..')) {
      error('备份目录须为 Oracle 执行端的绝对路径，不允许路径跳转或命令字符。'); return
    }
    const previous = view.settings, binding = previous.backup_execution || {}
    const scope = view.oracle_container_scope === 'PDB' ? fields.scope.value : null
    const sid = fields.sid.value.trim() || null, parallelism = Number(fields.parallelism.value)
    const switching = previous.tool !== 'RMAN_SSH'
    if (!switching && selected.host?.host_id === binding.ssh_host_id && selected.identity?.identity_id === binding.ssh_identity_id
        && sid === (binding.oracle_sid ?? null) && directory === previous.backup_directory
        && scope === (previous.oracle_backup_scope ?? null) && parallelism === previous.backup_parallelism) {
      dialog.close(); return
    }
    lock(true); error('')
    try {
      if (!selected.host) {
        Object.assign(selected, await request(path + '/oracle-ssh/bindings', json('POST', {
          host_resource_id: selected.candidate.host_resource_id, profile_id: selected.profile.profile_id, expected_revision: selected.profile.revision,
        })))
      }
      await request(path + '/backup', json('PUT', {
        expected_revision: view.revision, backup_identity: null,
        settings: {
          backup_execution: {tool:'RMAN_SSH', oracle_sid:sid, allow_cdb_backup:scope === 'DATABASE',
            ssh_host_id:selected.host.host_id, ssh_identity_id:selected.identity.identity_id},
          oracle_backup_scope:scope, storage_key:null, backup_directory:directory, backup_parallelism:parallelism,
          backup_storage_resource_id:previous.backup_storage_resource_id ?? null,
          backup_schedule:switching ? null : previous.backup_schedule,
          backup_incremental_schedule:null, backup_rotation:null,
          backup_timeout_seconds:previous.backup_timeout_seconds, backup_schedule_window_seconds:previous.backup_schedule_window_seconds,
        },
      }))
      dialog.close(); onSaved()
    } catch (cause) {
      error([403, 422].includes(cause?.status) && cause.message ? cause.message : cause?.status === 409
        ? '备份配置已被修改，请重新读取后保存。' : '未能保存备份配置，请重试。')
      el('retry').hidden = ![409, 422].includes(cause?.status)
    } finally { lock(false); showChoice() }
  }
  await load()
}

globalThis.KBotOpenHostSshConfig = openHostSshConfig
globalThis.KBotOpenOracleSshConfig = openOracleSshConfig
})();
