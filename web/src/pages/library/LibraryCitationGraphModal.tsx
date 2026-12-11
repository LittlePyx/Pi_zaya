import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert,
  Button,
  Empty,
  Modal,
  Select,
  Space,
  Spin,
  Tag,
} from 'antd'
import {
  ArrowRightOutlined,
  DeploymentUnitOutlined,
  ReadOutlined,
  ReloadOutlined,
} from '@ant-design/icons'
import {
  type LibraryCitationGraphEdge,
  type LibraryCitationGraphNode,
  libraryMetadataApi,
} from '../../api/libraryMetadata'
import { useSettingsStore } from '../../stores/settingsStore'

interface LibraryCitationGraphModalProps {
  open: boolean
  onClose: () => void
  onOpenPaperByName?: (pdfName: string) => void
}

export function LibraryCitationGraphModal({
  open,
  onClose,
  onOpenPaperByName,
}: LibraryCitationGraphModalProps) {
  const uiLocale = useSettingsStore((s) => s.uiLocale)
  const isZh = String(uiLocale || 'zh').toLowerCase().startsWith('zh')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [selectedPaper, setSelectedPaper] = useState<string>('')
  const [summary, setSummary] = useState<{ total_papers: number; connected_papers: number; edge_count: number } | null>(null)
  const [nodes, setNodes] = useState<LibraryCitationGraphNode[]>([])
  const [edges, setEdges] = useState<LibraryCitationGraphEdge[]>([])

  const loadGraph = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const res = await libraryMetadataApi.citationGraph()
      setSummary(res.summary)
      setNodes(res.nodes || [])
      setEdges(res.edges || [])
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || 'Failed to load citation graph'))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void loadGraph()
  }, [loadGraph, open])

  const connectedNodes = useMemo(
    () => nodes.filter((n) => n.in_degree + n.out_degree > 0),
    [nodes],
  )

  const topHubs = useMemo(
    () => connectedNodes.filter((n) => n.in_degree > 0).slice(0, 6),
    [connectedNodes],
  )

  const filteredEdges = useMemo(() => {
    if (!selectedPaper) return edges
    return edges.filter((e) => e.citing_pdf === selectedPaper || e.cited_pdf === selectedPaper)
  }, [edges, selectedPaper])

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={null}
      width={1020}
      destroyOnHidden
      title={(
        <div className="flex flex-wrap items-center gap-2 pr-6">
          <DeploymentUnitOutlined />
          <span>{isZh ? '本地文献库双向互引溯源图谱' : 'In-Library Bidirectional Citation Graph'}</span>
          {summary ? (
            <Space size={4}>
              <Tag color="blue" className="!m-0">
                {isZh ? `${summary.edge_count} 条互引链` : `${summary.edge_count} citation links`}
              </Tag>
              <Tag color="cyan" className="!m-0">
                {isZh
                  ? `${summary.connected_papers}/${summary.total_papers} 篇关联文献`
                  : `${summary.connected_papers}/${summary.total_papers} connected papers`}
              </Tag>
            </Space>
          ) : null}
        </div>
      )}
    >
      <div className="space-y-3" data-testid="library-citation-graph-modal">
        {error ? <Alert type="error" showIcon message={error} /> : null}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <Space size={8} wrap>
            <Select
              size="small"
              allowClear
              showSearch
              style={{ width: 360 }}
              placeholder={isZh ? '按单篇文献筛选上下游互引关系' : 'Filter upstream & downstream citations by paper'}
              value={selectedPaper || undefined}
              onChange={(val) => setSelectedPaper(val || '')}
              options={connectedNodes.map((n) => ({
                value: n.pdf_name,
                label: `${n.title} (${isZh ? `被库内引 ${n.in_degree} · 引库内 ${n.out_degree}` : `in ${n.in_degree} · out ${n.out_degree}`})`,
              }))}
              data-testid="citation-graph-paper-filter"
            />
            {selectedPaper ? (
              <Button size="small" onClick={() => setSelectedPaper('')} data-testid="citation-graph-clear-filter">
                {isZh ? '显示全部互引' : 'Show All'}
              </Button>
            ) : null}
          </Space>

          <Button
            size="small"
            icon={<ReloadOutlined />}
            loading={loading}
            onClick={() => { void loadGraph() }}
            data-testid="citation-graph-refresh"
          />
        </div>

        {topHubs.length > 0 && !selectedPaper ? (
          <div className="rounded-xl border border-[var(--border)] bg-[var(--panel-2)] p-2.5">
            <div className="mb-1.5 text-xs font-medium opacity-75">
              {isZh ? '库内高频被引基石文献（点击筛选引用它的后续工作）' : 'Most-Cited In-Library Foundational Papers (click to filter)'}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {topHubs.map((hub) => (
                <button
                  key={hub.pdf_name}
                  type="button"
                  onClick={() => setSelectedPaper(hub.pdf_name)}
                  className="inline-flex max-w-[300px] items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--panel)] px-2.5 py-1 text-xs hover:border-blue-400"
                  title={hub.title}
                  data-testid="citation-graph-hub-chip"
                >
                  <span className="truncate font-medium">{hub.title}</span>
                  <Tag color="geekblue" className="!m-0 !px-1.5 !text-[10px]">
                    {isZh ? `被库内引 ${hub.in_degree}` : `Cited by ${hub.in_degree}`}
                  </Tag>
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {loading && edges.length === 0 ? (
          <div className="flex h-48 items-center justify-center">
            <Spin />
          </div>
        ) : filteredEdges.length === 0 ? (
          <div className="py-10">
            <Empty
              description={isZh
                ? '暂未在已同步的参考文献目录中发现库内文献互引关系（可先执行参考文献同步）。'
                : 'No in-library citation links detected yet.'}
            />
          </div>
        ) : (
          <div className="max-h-[56vh] space-y-2.5 overflow-y-auto pr-1">
            {filteredEdges.map((edge) => (
              <div
                key={`${edge.citing_pdf}->${edge.cited_pdf}:${edge.ref_num}`}
                className="rounded-xl border border-[var(--border)] bg-[var(--panel)] p-3"
                data-testid="citation-graph-edge-row"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <Tag color="blue" className="!m-0">
                        {isZh ? '施引文献' : 'Citing'}
                      </Tag>
                      <span className="font-semibold" title={edge.citing_display_name}>
                        {edge.citing_title}
                      </span>
                      {edge.citing_year ? <span className="opacity-65">({edge.citing_year})</span> : null}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 pl-1 text-xs">
                      <ArrowRightOutlined className="opacity-60" />
                      <Tag color="purple" className="!m-0">
                        [{edge.ref_num}]
                        {edge.citing_page > 0 ? ` · p.${edge.citing_page}` : ''}
                      </Tag>
                      {edge.citing_heading ? (
                        <span className="truncate text-[11px] opacity-65" title={edge.citing_heading}>
                          {edge.citing_heading}
                        </span>
                      ) : null}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <Tag color="geekblue" className="!m-0">
                        {isZh ? '库内被引文献' : 'Cited in Library'}
                      </Tag>
                      <span className="font-medium" title={edge.cited_display_name}>
                        {edge.cited_title}
                      </span>
                      {edge.cited_year ? <span className="opacity-65">({edge.cited_year})</span> : null}
                    </div>
                  </div>

                  {onOpenPaperByName ? (
                    <Space size={6} wrap>
                      <Button
                        size="small"
                        icon={<ReadOutlined />}
                        onClick={() => {
                          onOpenPaperByName(edge.citing_pdf)
                          onClose()
                        }}
                        data-testid="citation-graph-open-citing"
                      >
                        {isZh ? '读施引论文' : 'Read Citing'}
                      </Button>
                      <Button
                        size="small"
                        onClick={() => {
                          onOpenPaperByName(edge.cited_pdf)
                          onClose()
                        }}
                        data-testid="citation-graph-open-cited"
                      >
                        {isZh ? '读被引基石' : 'Read Cited'}
                      </Button>
                    </Space>
                  ) : null}
                </div>

                {edge.citing_snippet ? (
                  <div
                    className="mt-2 rounded-lg bg-[var(--panel-2)] px-2.5 py-1.5 text-xs leading-relaxed opacity-85"
                    data-testid="citation-graph-edge-snippet"
                  >
                    “{edge.citing_snippet}”
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        )}
      </div>
    </Modal>
  )
}
