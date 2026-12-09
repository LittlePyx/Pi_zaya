import { Button, Dropdown, Tooltip } from 'antd'
import type { MenuProps } from 'antd'
import type { ReactNode } from 'react'
import { DownOutlined, ExperimentOutlined, ThunderboltOutlined } from '@ant-design/icons'
import { useT } from '../../i18n'
import type { ReasoningMode } from './useReasoningMode'

interface Props {
  value: ReasoningMode
  disabled?: boolean
  onChange: (mode: ReasoningMode) => void
}

export function ReasoningModeControl({
  value,
  disabled = false,
  onChange,
}: Props) {
  const S = useT()
  const meta = {
    fast: {
      label: S.chat_reasoning_fast,
      detail: S.chat_reasoning_fast_tip,
      icon: <ThunderboltOutlined />,
    },
    deep: {
      label: S.chat_reasoning_deep,
      detail: S.chat_reasoning_deep_tip,
      icon: <ExperimentOutlined />,
    },
  } satisfies Record<ReasoningMode, { label: string; detail: string; icon: ReactNode }>
  const selected = meta[value] || meta.fast
  const items: MenuProps['items'] = (['fast', 'deep'] as ReasoningMode[]).map((mode) => ({
    key: mode,
    icon: meta[mode].icon,
    label: (
      <div className="kb-external-source-option">
        <strong>{meta[mode].label}</strong>
        <span>{meta[mode].detail}</span>
      </div>
    ),
  }))

  return (
    <Tooltip title={`${S.chat_reasoning_label} — ${selected.detail}`}>
      <Dropdown
        trigger={['click']}
        disabled={disabled}
        menu={{
          items,
          selectable: true,
          selectedKeys: [value],
          onClick: ({ key }) => {
            onChange(key as ReasoningMode)
          },
        }}
      >
        <Button
          className={`kb-reasoning-mode-btn is-${value}`}
          icon={selected.icon}
          disabled={disabled}
          data-testid="chat-reasoning-mode-control"
          aria-label={`${S.chat_reasoning_label}: ${selected.label}`}
        >
          {selected.label}
          <DownOutlined className="kb-external-source-chevron" />
        </Button>
      </Dropdown>
    </Tooltip>
  )
}
