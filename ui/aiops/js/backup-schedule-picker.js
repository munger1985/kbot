import { mountTimePicker } from "../../shared/time-picker.js?v=20261102_1";
import { backupCycleLabel, backupWeekdays, readBackupCycle } from "./backup-cycle.js?v=20261125_backup_cycle";

// 复用巡检的时分选择器；一个控件可以独立编辑全量或增量周期。
export function mountBackupCyclePicker(root, label) {
  const id = root.id + "-time";
  root.innerHTML = `<strong>${label}</strong>
    <div class="backup-cycle-line">
      <label>执行频率<select aria-label="${label}执行频率" data-frequency>
        <option value="NONE">暂不安排</option><option value="DAILY">每天</option>
        <option value="WEEKLY">每周</option><option value="MONTHLY">每月</option>
        <option value="EXISTING" hidden disabled>沿用原有规则</option>
      </select></label>
      <label data-month>执行日期<select aria-label="${label}执行日期">${Array.from({ length: 31 }, (_, i) => `<option value="${i+1}">${i+1} 日</option>`).join("")}</select></label>
      <div class="control-field" data-time><label for="${id}">执行时间</label><span class="time-picker">
        <input id="${id}" class="time-picker-input" type="text" inputmode="numeric" autocomplete="off" placeholder="请选择时间" maxlength="5" aria-label="${label}执行时间">
        <button class="icon-button time-picker-trigger" type="button" aria-label="选择时间"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3 2"/></svg></button>
      </span></div>
    </div>
    <div class="backup-cycle-days" data-days role="group" aria-label="${label}执行星期">
      ${backupWeekdays.map(day => `<label><input type="checkbox" value="${day.value}">${day.label}</label>`).join("")}
    </div>
    <small data-summary class="field-help" aria-live="polite"></small>
    <small data-month-note class="field-help">当月没有该日期时跳过。</small>`;
  const frequency = root.querySelector("[data-frequency]"), month = root.querySelector("[data-month]");
  const monthDay = month.querySelector("select"), days = root.querySelector("[data-days]");
  const time = root.querySelector("[data-time]"), input = time.querySelector("input");
  const boundDays = [...days.querySelectorAll("input")];
  const summary = root.querySelector("[data-summary]"), note = root.querySelector("[data-month-note]");
  const timePicker = mountTimePicker(time.querySelector(".time-picker"));
  let visible = false, mandatory = false;
  const read = () => ({ frequency: frequency.value, time: input.value,
    days: boundDays.filter(day => day.checked).map(day => day.value), monthDay: monthDay.value });
  function render() {
    const cycle = read();
    root.hidden = !visible;
    frequency.disabled = !visible;
    frequency.options[0].disabled = mandatory;
    frequency.options[0].textContent = mandatory ? "请选择周期" : "暂不安排";
    const selectable = visible && !["NONE", "EXISTING"].includes(cycle.frequency);
    time.hidden = input.disabled = !selectable;
    input.required = selectable;
    days.hidden = !visible || cycle.frequency !== "WEEKLY";
    boundDays.forEach(day => { day.disabled = days.hidden; });
    month.hidden = monthDay.disabled = !visible || cycle.frequency !== "MONTHLY";
    summary.textContent = backupCycleLabel(cycle);
    summary.hidden = !summary.textContent;
    note.hidden = month.hidden || Number(monthDay.value) <= 28;
    timePicker.sync();
  }
  root.addEventListener("input", render);
  root.addEventListener("change", render);
  return { read,
    load(expression) {
      const cycle = readBackupCycle(expression), existing = frequency.querySelector('[value="EXISTING"]');
      existing.hidden = existing.disabled = cycle.frequency !== "EXISTING";
      frequency.value = cycle.frequency;
      monthDay.value = cycle.monthDay;
      input.value = cycle.time;
      boundDays.forEach(day => { day.checked = cycle.days.includes(day.value); });
      render();
    },
    configure(show, required) { visible = show; mandatory = required; render(); },
  };
}
