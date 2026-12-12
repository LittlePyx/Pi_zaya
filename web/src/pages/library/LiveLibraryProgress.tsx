import { useMemo } from 'react'
import type { ReferenceSyncStats } from '../../api/references'
import type { WorkbenchMetricItem, WorkbenchTone } from '../../components/library/WorkbenchPrimitives'
import { useT } from '../../i18n'
import { useLibraryStore } from '../../stores/libraryStore'
import { LibraryStickyStatus } from './LibraryStickyStatus'
import { LibraryRefSyncCard } from './LibraryRefSyncCard'
import {
  conversionStageLabel, conversionTaskFraction, derivePageProgress, formatSeconds, numericStat, runningPagesLabel,
} from './libraryPageUtils'

const EMPTY_REF_SYNC_STATS: ReferenceSyncStats = {}

function useRefSyncDisplay() {
  const S = useT()
  const refSync = useLibraryStore((state) => state.refSync)
  const refSyncPercent = useMemo(
    () => (refSync && refSync.docsTotal > 0
      ? Math.round((refSync.docsDone / Math.max(1, refSync.docsTotal)) * 100)
      : 0),
    [refSync],
  )
  const refSyncStats = useMemo(() => refSync?.stats || EMPTY_REF_SYNC_STATS, [refSync?.stats])
  const refSyncDisplayMessage = (() => {
    if (!refSync) return S.lib_refsync_waiting
    if (refSync.current) {
      return S.lib_refsync_current.replace('{current}', refSync.current)
    }
    const refsTotal = numericStat(refSyncStats, 'refs_total')
    if (refSync.status === 'done' && refsTotal > 0) {
      const statusReady = numericStat(refSyncStats, 'refs_metadata_status_complete')
        + numericStat(refSyncStats, 'refs_metadata_status_crossref_enriched')
        + numericStat(refSyncStats, 'refs_metadata_status_bibliographic_ready')
        + numericStat(refSyncStats, 'refs_metadata_status_non_article_source_ok')
        + numericStat(refSyncStats, 'refs_metadata_status_no_doi_expected')
      const metadataReady = Math.max(numericStat(refSyncStats, 'refs_metadata_user_ready'), statusReady, numericStat(refSyncStats, 'refs_metadata_ready'))
      const onlineReady = Math.max(numericStat(refSyncStats, 'refs_crossref_ok'), numericStat(refSyncStats, 'refs_metadata_status_crossref_enriched'))
      const webSource = numericStat(refSyncStats, 'refs_web_source_ok')
      const nonArticle = numericStat(refSyncStats, 'refs_action_non_article_ok')
        || (numericStat(refSyncStats, 'refs_metadata_status_non_article_source_ok')
          + numericStat(refSyncStats, 'refs_metadata_status_no_doi_expected'))
      const manualRepair = numericStat(refSyncStats, 'refs_action_source_repair')
        || (numericStat(refSyncStats, 'refs_missing_reason_truncated_reference')
          + numericStat(refSyncStats, 'refs_missing_reason_low_confidence_match'))
      return S.lib_refsync_done_summary
        .replace('{ready}', String(metadataReady))
        .replace('{refsTotal}', String(refsTotal))
        .replace('{onlineReady}', String(onlineReady))
        .replace('{webSource}', String(webSource))
        .replace('{nonArticle}', String(nonArticle))
        .replace('{manualRepair}', String(manualRepair))
    }
    return refSync.message || S.lib_refsync_waiting
  })()
  return { refSync, refSyncDisplayMessage, refSyncPercent, refSyncStats }
}

export function LiveLibraryProgress() {
  const S = useT()
  const progress = useLibraryStore((state) => state.progress)
  const converting = useLibraryStore((state) => state.converting)
  const cancelConvert = useLibraryStore((state) => state.cancelConvert)
  const { refSync, refSyncDisplayMessage, refSyncPercent } = useRefSyncDisplay()
  const convertPercent = useMemo(() => {
    if (!progress || progress.total <= 0) return 0
    const tasks = Array.isArray(progress.activeTasks) ? progress.activeTasks : []
    let activeFraction = 0
    if (tasks.length > 0) {
      for (const task of tasks) {
        const taskProgress = derivePageProgress(task.cur_page_done, task.cur_page_total, task.cur_page_msg)
        activeFraction += conversionTaskFraction(
          task.conversion_stage,
          taskProgress.done,
          taskProgress.total,
        )
      }
    } else {
      const fallback = derivePageProgress(
        progress.curPageDone,
        progress.curPageTotal,
        progress.curPageMsg,
      )
      if (fallback.total > 0) {
        activeFraction = conversionTaskFraction(
          progress.conversionStage,
          fallback.done,
          fallback.total,
        )
      }
    }
    const rawPercent = Math.min(100, Math.round(((progress.completed + activeFraction) / Math.max(1, progress.total)) * 100))
    const stillRunning = progress.completed < progress.total
      && (
        Number(progress.activeCount || 0) > 0
        || tasks.length > 0
        || Boolean(String(progress.current || '').trim())
      )
    return stillRunning ? Math.min(rawPercent, 99) : rawPercent
  }, [progress])
  const convertPageProgress = useMemo(() => (
    derivePageProgress(
      Number(progress?.curPageDone || 0),
      Number(progress?.curPageTotal || 0),
      String(progress?.curPageMsg || ''),
    )
  ), [progress])
  const convertPagePercent = useMemo(
    () => (convertPageProgress.total > 0
      ? Math.round((convertPageProgress.done / Math.max(1, convertPageProgress.total)) * 100)
      : 0),
    [convertPageProgress],
  )
  const convertActiveSummary = useMemo(() => {
    const tasks = Array.isArray(progress?.activeTasks) ? progress.activeTasks : []
    if (!tasks.length) return ''
    const names = tasks.map((task) => String(task.name || '').trim()).filter(Boolean)
    if (!names.length) return ''
    const preview = names.slice(0, 3).join('\u3001')
    const suffix = names.length > 3 ? ' ...' : ''
    return `\u5e76\u884c\u4e2d ${tasks.length} \u7bc7\uff1a${preview}${suffix}`
  }, [progress])
  const convertStageLabel = useMemo(
    () => conversionStageLabel(String(progress?.conversionStage || ''), S),
    [progress, S],
  )
  const convertRunningPagesLabel = useMemo(
    () => runningPagesLabel(
      String(progress?.conversionStage || ''),
      progress?.runningPages,
      Number(progress?.runningPageCount || 0),
      Number(progress?.curPageTotal || 0),
      S,
    ),
    [progress, S],
  )
  return (
    <LibraryStickyStatus
      convertRunning={converting}
      convertProgress={progress}
      convertTitle={progress ? S.lib_convert_progress.replace('{done}', String(progress.completed)).replace('{total}', String(progress.total)) : ''}
      convertActiveSummary={convertActiveSummary}
      convertStageLabel={convertStageLabel}
      convertPageLabel={S.lib_convert_page_progress}
      convertRunningPagesLabel={convertRunningPagesLabel}
      convertPageProgress={convertPageProgress}
      convertPercent={convertPercent}
      convertPagePercent={convertPagePercent}
      stopLabel={S.lib_btn_stop_all}
      refSyncRunning={Boolean(refSync?.running)}
      refSyncTitle={S.lib_refsync_title}
      refSyncMessage={refSyncDisplayMessage}
      refSyncPercent={refSyncPercent}
      refSyncRunningLabel={S.lib_refsync_running}
      onStopConvert={cancelConvert}
    />
  )
}

export function LiveReferenceSync() {
  const S = useT()
  const { refSync, refSyncDisplayMessage, refSyncPercent, refSyncStats } = useRefSyncDisplay()
  const refSyncMetricItems = useMemo<WorkbenchMetricItem[]>(() => {
    const refsTotal = numericStat(refSyncStats, 'refs_total')
    const docsTotal = refSync?.docsTotal ?? numericStat(refSyncStats, 'docs_total')
    const docsDone = refSync?.docsDone ?? numericStat(refSyncStats, 'docs_indexed')
    const statusReady = numericStat(refSyncStats, 'refs_metadata_status_complete')
      + numericStat(refSyncStats, 'refs_metadata_status_crossref_enriched')
      + numericStat(refSyncStats, 'refs_metadata_status_bibliographic_ready')
      + numericStat(refSyncStats, 'refs_metadata_status_non_article_source_ok')
      + numericStat(refSyncStats, 'refs_metadata_status_no_doi_expected')
    const metadataReady = Math.max(numericStat(refSyncStats, 'refs_metadata_user_ready'), statusReady, numericStat(refSyncStats, 'refs_metadata_ready'))
    const network = numericStat(refSyncStats, 'crossref_network_attempts')
    const elapsed = numericStat(refSyncStats, 'elapsed_s')
    return [
      { key: 'docs', label: S.lib_refsync_metric_docs, value: `${docsDone}/${docsTotal || 0}`, tone: 'good' },
      { key: 'refs', label: S.lib_refsync_metric_refs, value: refsTotal, tone: 'good' },
      { key: 'ready', label: S.lib_refsync_metric_ready, value: `${metadataReady}/${refsTotal}`, tone: 'info' },
      { key: 'network_elapsed', label: S.lib_refsync_metric_network_elapsed, value: `${network} / ${formatSeconds(elapsed)}`, tone: 'info' },
    ]
  }, [S, refSyncStats, refSync?.docsDone, refSync?.docsTotal])
  const refSyncQueueItems = useMemo<WorkbenchMetricItem[]>(() => {
    const onlineReady = Math.max(numericStat(refSyncStats, 'refs_crossref_ok'), numericStat(refSyncStats, 'refs_metadata_status_crossref_enriched'))
    const webSource = numericStat(refSyncStats, 'refs_web_source_ok')
    const nonArticle = numericStat(refSyncStats, 'refs_action_non_article_ok')
      || (numericStat(refSyncStats, 'refs_metadata_status_non_article_source_ok')
        + numericStat(refSyncStats, 'refs_metadata_status_no_doi_expected'))
    const manualRepair = numericStat(refSyncStats, 'refs_action_source_repair')
      || (numericStat(refSyncStats, 'refs_missing_reason_truncated_reference')
        + numericStat(refSyncStats, 'refs_missing_reason_low_confidence_match'))
    return [
      { key: 'online_ready', label: S.lib_refsync_metric_online_ready, value: onlineReady, tone: onlineReady > 0 ? 'good' : 'info' },
      { key: 'web_source', label: S.lib_refsync_metric_web_source, value: webSource, tone: webSource > 0 ? 'good' : 'info' },
      { key: 'non_article', label: S.lib_refsync_metric_non_article, value: nonArticle, tone: nonArticle > 0 ? 'good' : 'info' },
      { key: 'manual_repair', label: S.lib_refsync_metric_manual_repair, value: manualRepair, tone: manualRepair > 0 ? 'warn' : 'good' },
    ]
  }, [S, refSyncStats])
  const refSyncMetaText = useMemo(() => {
    if (!refSync) return ''
    return S.lib_refsync_hint
      .replace('{docsDone}', String(refSync.docsDone))
      .replace('{docsTotal}', String(refSync.docsTotal ?? numericStat(refSyncStats, 'docs_total')))
      .replace('{refsTotal}', String(numericStat(refSyncStats, 'refs_total')))
  }, [S, refSyncStats, refSync])
  const showRefSyncCard = Boolean(refSync && (
    refSync.running
    || refSync.status === 'done'
    || refSync.status === 'error'
    || Boolean(refSync.error)
  ))
  const refSyncStatusTone: WorkbenchTone = refSync?.running
    ? 'processing'
    : refSync?.status === 'error'
      ? 'danger'
      : refSync?.status === 'done'
        ? 'good'
        : 'neutral'
  const refSyncStatusLabel = refSync?.running
    ? S.lib_refsync_running
    : refSync?.status === 'done'
      ? S.run_ok
      : refSync?.status === 'error'
        ? S.lib_draft_error
        : S.lib_refsync_idle
  if (!showRefSyncCard || !refSync) return null
  return (
    <LibraryRefSyncCard
      title={S.lib_card_refsync}
      message={refSyncDisplayMessage}
      metaText={refSyncMetaText}
      statusLabel={refSyncStatusLabel}
      statusTone={refSyncStatusTone}
      percent={refSyncPercent}
      docsTotal={refSync.docsTotal}
      running={refSync.running}
      status={refSync.status}
      metricItems={refSyncMetricItems}
      queueItems={refSyncQueueItems}
      error={refSync.error}
    />
  )
}
