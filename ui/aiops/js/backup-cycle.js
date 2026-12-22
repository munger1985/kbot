// 计划选择器只编辑可无损表示的规则；不能表示的既有规则原样保留。
export const backupWeekdays = [
  { value: '1', label: '周一' }, { value: '2', label: '周二' }, { value: '3', label: '周三' },
  { value: '4', label: '周四' }, { value: '5', label: '周五' }, { value: '6', label: '周六' },
  { value: '0', label: '周日' },
]

export function readBackupCycle(expression) {
  const draft = { frequency: expression ? 'EXISTING' : 'NONE', time: '02:00', days: [], monthDay: '1' }
  const fields = expression?.trim().split(/\s+/) ?? []
  if (fields.length !== 5) return draft
  const [minute, hour, day, month, weekday] = fields
  if (month !== '*' || !/^\d{1,2}$/.test(minute) || !/^\d{1,2}$/.test(hour) || +minute > 59 || +hour > 23) return draft
  const time = [hour, minute].map(value => value.padStart(2, '0')).join(':')
  if (day === '*' && weekday === '*') return { ...draft, time, frequency: 'DAILY' }
  if (day === '*' && /^[0-7](,[0-7])*$/.test(weekday)) {
    const days = weekday.split(',').map(value => value === '7' ? '0' : value)
    return { ...draft, time, frequency: 'WEEKLY', days: backupWeekdays.filter(item => days.includes(item.value)).map(item => item.value) }
  }
  if (weekday === '*' && /^\d{1,2}$/.test(day) && +day >= 1 && +day <= 31) {
    return { ...draft, time, frequency: 'MONTHLY', monthDay: String(+day) }
  }
  return draft
}

export function backupCycleExpression(draft, original = '') {
  if (draft.frequency === 'EXISTING') return original || null
  const time = /^([01]\d|2[0-3]):([0-5]\d)$/.exec(draft.time)
  if (!time) return null
  const base = `${+time[2]} ${+time[1]}`
  const days = backupWeekdays.filter(item => draft.days.includes(item.value)).map(item => item.value)
  const expression = draft.frequency === 'DAILY' ? `${base} * * *`
    : draft.frequency === 'WEEKLY' && days.length ? `${base} * * ${days.join(',')}`
      : draft.frequency === 'MONTHLY' && /^(?:[1-9]|[12]\d|3[01])$/.test(draft.monthDay) ? `${base} ${draft.monthDay} * *` : null
  if (expression && original && expression === backupCycleExpression(readBackupCycle(original))) return original
  return expression
}

export function backupCycleLabel(draft) {
  if (draft.frequency === 'EXISTING') return '沿用原有规则'
  if (draft.frequency === 'DAILY') return `每天 ${draft.time}`
  if (draft.frequency === 'WEEKLY') {
    const days = backupWeekdays.filter(item => draft.days.includes(item.value)).map(item => item.label)
    return days.length ? `每周 ${days.join('、')} ${draft.time}` : '请选择至少一个星期'
  }
  if (draft.frequency === 'MONTHLY') return `每月 ${draft.monthDay} 日 ${draft.time}`
  return ''
}
