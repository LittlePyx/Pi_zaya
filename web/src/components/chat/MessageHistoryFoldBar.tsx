import { Button } from 'antd'

export function MessageHistoryFoldBar({
  hiddenCount,
  onExpandMore,
  onExpandAll,
}: {
  hiddenCount: number
  onExpandMore: () => void
  onExpandAll: () => void
}) {
  if (hiddenCount <= 0) return null
  return (
    <div
      className="kb-message-history-fold-bar"
      data-testid="message-history-fold-bar"
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 10,
        padding: '6px 14px',
        margin: '4px auto 10px',
        borderRadius: 999,
        border: '1px solid var(--border-subtle, rgba(0,0,0,0.1))',
        background: 'var(--bg-elevated, rgba(0,0,0,0.025))',
        fontSize: 12,
      }}
    >
      <span style={{ opacity: 0.78 }}>
        已折叠早期 {hiddenCount} 条记录以保持公式与引用渲染流畅
      </span>
      <Button size="small" type="link" onClick={onExpandMore} data-testid="message-history-expand-more">
        展开更多 (+24)
      </Button>
      <Button size="small" type="link" onClick={onExpandAll} data-testid="message-history-expand-all">
        展开全部
      </Button>
    </div>
  )
}
