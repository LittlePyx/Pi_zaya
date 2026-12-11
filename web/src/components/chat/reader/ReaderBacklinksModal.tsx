import { Button, Empty, Modal, Tag } from 'antd'
import { BookOutlined, LinkOutlined, TableOutlined } from '@ant-design/icons'
import type { PaperBacklinksResponse } from '../../../api/evidenceInsights'

interface ReaderBacklinksModalProps {
  open: boolean
  data: PaperBacklinksResponse | null
  onClose: () => void
  onJumpToPage?: (page: number) => void
}

export function ReaderBacklinksModal({
  open,
  data,
  onClose,
  onJumpToPage,
}: ReaderBacklinksModalProps) {
  const notes = data?.notes || []
  const matrices = data?.matrices || []
  const totalCount = Number(data?.total_count || 0)

  return (
    <Modal
      open={open}
      onCancel={onClose}
      footer={[
        <Button key="close" data-testid="reader-backlinks-close" onClick={onClose}>
          关闭
        </Button>,
      ]}
      width={720}
      destroyOnHidden
      title={(
        <span>
          <LinkOutlined style={{ marginRight: 8 }} />
          引用本篇的研究笔记与证据矩阵
          {data?.source_pdf ? ` · ${data.source_pdf}` : ''}
        </span>
      )}
    >
      <div className="kb-reader-backlinks-body" data-testid="reader-backlinks-modal">
        {totalCount <= 0 ? (
          <Empty description="暂无研究笔记或证据矩阵引用本篇论文" />
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16, maxHeight: '62vh', overflowY: 'auto' }}>
            {notes.length > 0 ? (
              <section data-testid="reader-backlinks-notes">
                <div style={{ fontWeight: 600, marginBottom: 8, display: 'flex', alignItems: 'center', gap: 6 }}>
                  <BookOutlined />
                  <span>研究笔记 ({notes.length})</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {notes.map((note) => (
                    <article
                      key={note.note_id}
                      style={{
                        border: '1px solid var(--border-subtle, rgba(0,0,0,0.1))',
                        borderRadius: 10,
                        padding: '10px 12px',
                        background: 'var(--bg-elevated, rgba(0,0,0,0.02))',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                        <strong>{note.title}</strong>
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                          {note.pages.map((p) => (
                            <Button
                              key={p}
                              size="small"
                              type="link"
                              data-testid={`reader-backlink-jump-p${p}`}
                              onClick={() => {
                                onJumpToPage?.(p)
                                onClose()
                              }}
                            >
                              跳至 P{p}
                            </Button>
                          ))}
                          <Button
                            size="small"
                            onClick={() => {
                              window.open(`/notes?note=${encodeURIComponent(note.note_id)}`, '_blank', 'noopener')
                            }}
                          >
                            打开笔记
                          </Button>
                        </div>
                      </div>
                      {note.anchors.map((anc, idx) => (
                        <div key={idx} style={{ marginTop: 6, fontSize: 12.5, opacity: 0.85 }}>
                          {(anc.page_start || anc.heading_path) ? (
                            <div style={{ marginBottom: 2 }}>
                              {anc.page_start ? <Tag color="blue">p.{anc.page_start}</Tag> : null}
                              {anc.heading_path ? <span>{anc.heading_path}</span> : null}
                            </div>
                          ) : null}
                          {anc.snippet ? (
                            <div style={{ fontStyle: 'italic', lineHeight: 1.45 }}>{anc.snippet}</div>
                          ) : null}
                        </div>
                      ))}
                    </article>
                  ))}
                </div>
              </section>
            ) : null}

            {matrices.length > 0 ? (
              <section data-testid="reader-backlinks-matrices">
                <div style={{ fontWeight: 600, marginBottom: 8, display: 'flex', alignItems: 'center', gap: 6 }}>
                  <TableOutlined />
                  <span>证据对比矩阵 ({matrices.length})</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {matrices.map((mat) => (
                    <article
                      key={mat.matrix_id}
                      style={{
                        border: '1px solid var(--border-subtle, rgba(0,0,0,0.1))',
                        borderRadius: 10,
                        padding: '10px 12px',
                        background: 'var(--bg-elevated, rgba(0,0,0,0.02))',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                        <div>
                          <strong>{mat.title}</strong>
                          {mat.project_name ? <span style={{ marginLeft: 8, opacity: 0.7, fontSize: 12 }}>({mat.project_name})</span> : null}
                          <Tag color={mat.quality_status === 'verified' ? 'green' : 'default'} style={{ marginLeft: 8 }}>
                            {mat.quality_status}
                          </Tag>
                        </div>
                        <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                          {mat.pages.map((p) => (
                            <Button
                              key={p}
                              size="small"
                              type="link"
                              onClick={() => {
                                onJumpToPage?.(p)
                                onClose()
                              }}
                            >
                              跳至 P{p}
                            </Button>
                          ))}
                        </div>
                      </div>
                      {mat.anchors.slice(0, 3).map((anc, idx) => (
                        <div key={idx} style={{ marginTop: 6, fontSize: 12.5, opacity: 0.85 }}>
                          <div>
                            {anc.field ? <Tag>{anc.field}</Tag> : null}
                            {anc.page_start ? <Tag color="blue">p.{anc.page_start}</Tag> : null}
                            {anc.heading_path ? <span>{anc.heading_path}</span> : null}
                          </div>
                          {anc.snippet ? <div style={{ marginTop: 2, lineHeight: 1.45 }}>{anc.snippet}</div> : null}
                        </div>
                      ))}
                    </article>
                  ))}
                </div>
              </section>
            ) : null}
          </div>
        )}
      </div>
    </Modal>
  )
}
