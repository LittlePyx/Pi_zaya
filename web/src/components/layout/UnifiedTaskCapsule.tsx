import { useMemo, useState } from 'react'
import { Button, Progress, Tag } from 'antd'
import {
  CheckCircleOutlined,
  LoadingOutlined,
  RightOutlined,
  SyncOutlined,
} from '@ant-design/icons'
import { useLocation, useNavigate } from 'react-router-dom'
import { useLibraryStore } from '../../stores/libraryStore'

interface ActiveTaskSummary {
  key: string
  label: string
  detail: string
  percent?: number
  tone: 'blue' | 'cyan' | 'gold'
}

export function UnifiedTaskCapsule() {
  const nav = useNavigate()
  const loc = useLocation()
  const converting = useLibraryStore((s) => s.converting)
  const progress = useLibraryStore((s) => s.progress)
  const pendingRepairReindex = useLibraryStore((s) => s.pendingRepairReindex)
  const pendingRepairRunIds = useLibraryStore((s) => s.pendingRepairRunIds)
  const refSync = useLibraryStore((s) => s.refSync)
  const fileCounts = useLibraryStore((s) => s.fileCounts)
  const [expanded, setExpanded] = useState(false)

  const tasks = useMemo<ActiveTaskSummary[]>(() => {
    const list: ActiveTaskSummary[] = []
    const runningFiles = Number(fileCounts?.running || 0) + Number(fileCounts?.reconverting || 0)
    const queuedFiles = Number(fileCounts?.queued || 0)
    const convActive = Boolean(
      converting
      || runningFiles > 0
      || queuedFiles > 0
      || (progress && Number(progress.activeCount || 0) > 0),
    )

    if (convActive) {
      const total = Math.max(1, Number(progress?.total || runningFiles + queuedFiles || 1))
      const done = Math.min(total, Number(progress?.completed || 0))
      const pct = Math.min(99, Math.max(5, Math.round((done / total) * 100)))
      const curName = String(progress?.current || progress?.activeTasks?.[0]?.name || '').trim()
      const pageSuffix = progress && Number(progress.curPageTotal || 0) > 0
        ? ` · P${progress.curPageDone || 0}/${progress.curPageTotal}`
        : ''
      list.push({
        key: 'pdf_convert',
        label: `PDF 转换入库 (${done}/${total})`,
        detail: curName ? `${curName}${pageSuffix}` : `运行中 ${runningFiles} · 排队 ${queuedFiles}`,
        percent: pct,
        tone: 'blue',
      })
    }

    if (pendingRepairReindex || (pendingRepairRunIds && pendingRepairRunIds.length > 0)) {
      list.push({
        key: 'quality_repair',
        label: '定点页重转与索引更新',
        detail: pendingRepairRunIds.length > 0
          ? `${pendingRepairRunIds.length} 项修复批次同步中`
          : '等待重修后自动重建索引',
        tone: 'gold',
      })
    }

    if (refSync?.running) {
      const total = Math.max(1, Number(refSync.docsTotal || 1))
      const done = Math.min(total, Number(refSync.docsDone || 0))
      const pct = Math.min(99, Math.max(5, Math.round((done / total) * 100)))
      list.push({
        key: 'ref_sync',
        label: `参考文献题录同步 (${done}/${total})`,
        detail: String(refSync.current || refSync.message || 'Crossref 元数据校验中'),
        percent: pct,
        tone: 'cyan',
      })
    }

    return list
  }, [converting, fileCounts, pendingRepairReindex, pendingRepairRunIds, progress, refSync])

  if (tasks.length <= 0) return null

  const primary = tasks[0]

  return (
    <div
      className="kb-unified-task-capsule-wrap"
      data-testid="unified-task-capsule"
      style={{
        position: 'fixed',
        right: 18,
        bottom: 18,
        zIndex: 1040,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'flex-end',
        gap: 8,
      }}
    >
      {expanded ? (
        <div
          data-testid="unified-task-capsule-panel"
          style={{
            width: 310,
            padding: '12px 14px',
            borderRadius: 12,
            border: '1px solid var(--border-subtle, rgba(0,0,0,0.12))',
            background: 'var(--panel, #ffffff)',
            boxShadow: '0 10px 28px rgba(15, 23, 42, 0.14)',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <strong style={{ fontSize: 13 }}>
              <SyncOutlined spin style={{ marginRight: 6 }} />
              后台任务中心 ({tasks.length})
            </strong>
            <Button size="small" type="text" onClick={() => setExpanded(false)}>
              收起
            </Button>
          </div>

          {tasks.map((t) => (
            <div
              key={t.key}
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                background: 'var(--bg-elevated, rgba(0,0,0,0.03))',
                fontSize: 12,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                <span style={{ fontWeight: 600 }}>{t.label}</span>
                <Tag color={t.tone} style={{ margin: 0 }}>运行中</Tag>
              </div>
              <div
                style={{
                  marginTop: 4,
                  opacity: 0.78,
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                }}
                title={t.detail}
              >
                {t.detail}
              </div>
              {typeof t.percent === 'number' ? (
                <Progress percent={t.percent} size="small" showInfo={false} style={{ marginTop: 4, marginBottom: 0 }} />
              ) : null}
            </div>
          ))}

          {loc.pathname !== '/library' ? (
            <Button
              size="small"
              type="primary"
              icon={<RightOutlined />}
              onClick={() => {
                setExpanded(false)
                nav('/library')
              }}
              data-testid="unified-task-capsule-open-library"
            >
              前往文献库查看详情
            </Button>
          ) : (
            <div style={{ fontSize: 11.5, opacity: 0.7, display: 'flex', alignItems: 'center', gap: 4 }}>
              <CheckCircleOutlined />
              <span>当前已在文献库页面实时同步</span>
            </div>
          )}
        </div>
      ) : null}

      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        data-testid="unified-task-capsule-pill"
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 8,
          padding: '6px 14px',
          borderRadius: 999,
          border: '1px solid var(--border-subtle, rgba(37, 99, 235, 0.28))',
          background: 'var(--panel, #ffffff)',
          boxShadow: '0 6px 18px rgba(15, 23, 42, 0.12)',
          fontSize: 12.5,
          fontWeight: 500,
          cursor: 'pointer',
        }}
      >
        <LoadingOutlined style={{ color: '#2563eb' }} />
        <span>{primary.label}</span>
        {tasks.length > 1 ? (
          <Tag color="blue" style={{ margin: 0, borderRadius: 999 }}>
            +{tasks.length - 1}
          </Tag>
        ) : null}
      </button>
    </div>
  )
}
