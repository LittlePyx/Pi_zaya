import { useMemo, useState } from 'react'
import { Button, Checkbox, Empty, Modal, Segmented, Space, Tag } from 'antd'
import {
  AppstoreOutlined,
  BarsOutlined,
  DeleteOutlined,
  FilePdfOutlined,
  MessageOutlined,
  ReadOutlined,
} from '@ant-design/icons'
import {
  buildCrossPaperComparisonPrompt,
  type CompareBoardItem,
  useCompareBoardStore,
} from '../../../stores/compareBoardStore'
import { buildReaderBlockFollowupPrompt } from '../useReaderStructuredBlockActions'
import type { ReaderInspectableBlock } from './ReaderBlockInspectorModal'
import { useT } from '../../../i18n'

interface CrossPaperCompareBoardModalProps {
  open: boolean
  uiLocale?: string
  onClose: () => void
  onInspectPdf: (target: ReaderInspectableBlock) => void
  onOpenPaper?: (item: CompareBoardItem) => void
  onSendToChat?: (prompt: string) => void
}

export function CrossPaperCompareBoardModal({
  open,
  uiLocale = 'zh',
  onClose,
  onInspectPdf,
  onOpenPaper,
  onSendToChat,
}: CrossPaperCompareBoardModalProps) {
  const S = useT()
  const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')
  const items = useCompareBoardStore((s) => s.items)
  const removeItem = useCompareBoardStore((s) => s.removeItem)
  const clearAll = useCompareBoardStore((s) => s.clearAll)

  const [kindFilter, setKindFilter] = useState<'all' | 'figure' | 'table' | 'equation'>('all')
  const [singleColumn, setSingleColumn] = useState(false)
  const [uncheckedIds, setUncheckedIds] = useState<Set<string>>(() => new Set())

  const filteredItems = useMemo(
    () => (kindFilter === 'all' ? items : items.filter((item) => item.kind === kindFilter)),
    [items, kindFilter],
  )

  const selectedItems = useMemo(
    () => filteredItems.filter((item) => !uncheckedIds.has(item.id)),
    [filteredItems, uncheckedIds],
  )

  const distinctPaperCount = useMemo(
    () => new Set(items.map((item) => item.sourcePath.replace(/\\/g, '/').toLowerCase())).size,
    [items],
  )

  const toggleChecked = (id: string) => {
    setUncheckedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const handleOpenPdf = (item: CompareBoardItem) => {
    onInspectPdf({
      mode: 'pdf',
      sourcePath: item.sourcePath,
      sourceName: item.sourceName,
      kind: item.kind,
      blockId: item.blockId,
      anchorId: item.anchorId,
      number: item.number,
      page: Math.max(1, item.page || 1),
      headingPath: item.headingPath,
      snippet: item.snippet,
      followupPrompt: buildReaderBlockFollowupPrompt({
        kind: item.kind,
        number: item.number,
        page: Math.max(1, item.page || 1),
        headingPath: item.headingPath,
        sourceName: item.sourceName,
        snippet: item.snippet,
        isZh,
      }),
    })
  }

  const handleSendComparison = () => {
    if (!onSendToChat || selectedItems.length === 0) return
    const prompt = buildCrossPaperComparisonPrompt(selectedItems, isZh)
    if (!prompt) return
    onSendToChat(prompt)
    onClose()
  }

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={1060}
      destroyOnHidden
      title={(
        <div className="flex flex-wrap items-center gap-2 pr-6">
          <span>{S.compare_board_title || (isZh ? '跨论文图表与公式并排比对板' : 'Cross-Paper Figure & Table Pinboard')}</span>
          <Tag color="blue" className="!m-0">
            {isZh ? `${items.length} 项 · ${distinctPaperCount} 篇论文` : `${items.length} blocks · ${distinctPaperCount} papers`}
          </Tag>
        </div>
      )}
    >
      <div data-testid="cross-paper-compare-board-modal" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Space size={8} wrap>
            <Segmented
              size="small"
              value={kindFilter}
              onChange={(val) => setKindFilter(val as 'all' | 'figure' | 'table' | 'equation')}
              options={[
                { label: isZh ? '全部' : 'All', value: 'all' },
                { label: isZh ? '插图 Fig.' : 'Figures', value: 'figure' },
                { label: isZh ? '表格 Table' : 'Tables', value: 'table' },
                { label: isZh ? '公式 Eq.' : 'Equations', value: 'equation' },
              ]}
              data-testid="compare-board-filter"
            />
            <Button
              size="small"
              icon={singleColumn ? <AppstoreOutlined /> : <BarsOutlined />}
              onClick={() => setSingleColumn((v) => !v)}
              data-testid="compare-board-layout-toggle"
            >
              {singleColumn
                ? (isZh ? '切换双列并排' : '2-Column Grid')
                : (isZh ? '切换单列宽幅' : '1-Column Wide')}
            </Button>
          </Space>

          <Space size={8} wrap>
            {onSendToChat ? (
              <Button
                type="primary"
                size="small"
                icon={<MessageOutlined />}
                disabled={selectedItems.length === 0}
                onClick={handleSendComparison}
                data-testid="compare-board-send-chat"
              >
                {isZh
                  ? `带入对话并排追问 (${selectedItems.length})`
                  : `Compare in Chat (${selectedItems.length})`}
              </Button>
            ) : null}
            <Button
              size="small"
              danger
              icon={<DeleteOutlined />}
              disabled={items.length === 0}
              onClick={clearAll}
              data-testid="compare-board-clear"
            >
              {isZh ? '清空' : 'Clear'}
            </Button>
          </Space>
        </div>

        {filteredItems.length === 0 ? (
          <div className="py-10">
            <Empty
              description={isZh
                ? '在阅读器任意插图、表格或公式右下角点击“加入对比板”，即可跨论文同屏并排核对实验条件与原 PDF 页。'
                : 'Click "Compare" on any figure, table, or equation in the Reader to pin blocks across papers side-by-side.'}
            />
          </div>
        ) : (
          <div className={`kb-reader-compare-board-grid ${singleColumn ? 'is-single' : ''}`}>
            {filteredItems.map((item) => {
              const checked = !uncheckedIds.has(item.id)
              return (
                <div key={item.id} className="kb-compare-card" data-testid="compare-board-card">
                  <div className="kb-compare-card-head">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Checkbox
                          checked={checked}
                          onChange={() => toggleChecked(item.id)}
                          aria-label={item.label}
                        />
                        <Tag color={item.kind === 'figure' ? 'geekblue' : item.kind === 'table' ? 'purple' : 'cyan'} className="!m-0 font-semibold">
                          {item.label}
                        </Tag>
                        <Tag className="!m-0">p.{Math.max(1, item.page || 1)}</Tag>
                        <span className="truncate text-xs font-medium opacity-85" title={item.sourceName}>
                          {item.sourceName}
                        </span>
                      </div>
                      {item.headingPath ? (
                        <div className="mt-1 truncate text-[11px] opacity-65" title={item.headingPath}>
                          {item.headingPath}
                        </div>
                      ) : null}
                    </div>
                  </div>

                  <div className="kb-compare-card-body">
                    {item.previewHtml ? (
                      <div
                        className="kb-md"
                        dangerouslySetInnerHTML={{ __html: item.previewHtml }}
                      />
                    ) : item.imageUrl ? (
                      <div className="space-y-2">
                        <img src={item.imageUrl} alt={item.label} />
                        <div className="text-xs opacity-80">{item.snippet}</div>
                      </div>
                    ) : (
                      <div className="whitespace-pre-wrap text-xs">{item.snippet}</div>
                    )}
                  </div>

                  <div className="kb-compare-card-foot">
                    <Space size={6} wrap>
                      <Button
                        size="small"
                        icon={<FilePdfOutlined />}
                        onClick={() => handleOpenPdf(item)}
                        data-testid="compare-board-open-pdf"
                      >
                        {isZh ? `原 PDF 页 (p.${Math.max(1, item.page || 1)})` : `PDF Page (p.${Math.max(1, item.page || 1)})`}
                      </Button>
                      {onOpenPaper ? (
                        <Button
                          size="small"
                          icon={<ReadOutlined />}
                          onClick={() => onOpenPaper(item)}
                          data-testid="compare-board-open-paper"
                        >
                          {isZh ? '定位原文' : 'Locate in Paper'}
                        </Button>
                      ) : null}
                    </Space>
                    <Button
                      size="small"
                      type="text"
                      danger
                      icon={<DeleteOutlined />}
                      onClick={() => removeItem(item.id)}
                      data-testid="compare-board-remove"
                    >
                      {isZh ? '移除' : 'Remove'}
                    </Button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </Modal>
  )
}
