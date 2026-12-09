import { useState } from 'react'
import { Button, Popconfirm, Space, Typography, message } from 'antd'
import { DatabaseOutlined, ReloadOutlined } from '@ant-design/icons'
import {
  maintenanceApi,
  type MaintenanceStorageReport,
} from '../../api/maintenance'

const { Text } = Typography

function formatBytes(bytes: number | undefined): string {
  const n = Math.max(0, Number(bytes || 0))
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

interface SettingsStorageMaintenanceCardProps {
  initialStorage?: MaintenanceStorageReport
  S: Record<string, string>
  onRefreshParent?: () => void
}

export function SettingsStorageMaintenanceCard({
  initialStorage,
  S,
  onRefreshParent,
}: SettingsStorageMaintenanceCardProps) {
  const [overrideStorage, setOverrideStorage] = useState<MaintenanceStorageReport | null>(null)
  const [loading, setLoading] = useState(false)
  const [compacting, setCompacting] = useState(false)
  const [statusNote, setStatusNote] = useState('')

  const storage = overrideStorage || initialStorage || null

  const refreshStorage = async () => {
    setLoading(true)
    try {
      const next = await maintenanceApi.storage()
      setOverrideStorage(next)
      setStatusNote('')
    } catch (err) {
      message.error(err instanceof Error ? err.message : (S.settings_storage_load_failed || 'Storage check failed'))
    } finally {
      setLoading(false)
    }
  }

  const runCompact = async (dryRun: boolean) => {
    setCompacting(true)
    try {
      const res = await maintenanceApi.compactDatabases({
        dry_run: dryRun,
        create_backup: !dryRun,
      })
      const reclaimedLabel = formatBytes(res.reclaimed_bytes)
      if (dryRun) {
        const previewMsg = (S.settings_storage_dry_run_done || 'Estimated reclaimable space: {size}')
          .replace('{size}', reclaimedLabel)
        setStatusNote(previewMsg)
        message.info(previewMsg)
      } else {
        const doneMsg = (S.settings_storage_compact_done || 'Database compaction completed, reclaimed {size}')
          .replace('{size}', reclaimedLabel)
        setStatusNote(doneMsg)
        message.success(doneMsg)
        await refreshStorage()
        onRefreshParent?.()
      }
    } catch (err) {
      message.error(err instanceof Error ? err.message : (S.settings_storage_compact_failed || 'Database compaction failed'))
    } finally {
      setCompacting(false)
    }
  }

  const dbEntries = storage ? Object.values(storage.databases || {}).filter((item) => item.exists) : []

  return (
    <div
      className="rounded-xl border border-[var(--border)] bg-black/[0.02] p-3 dark:bg-white/[0.03]"
      data-testid="settings-storage-maintenance-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium">
          <DatabaseOutlined />
          <Text className="font-medium">
            {S.settings_storage_title || 'SQLite database storage'}
          </Text>
        </div>
        <Space size={6} wrap>
          <Button
            size="small"
            icon={<ReloadOutlined />}
            loading={loading}
            data-testid="settings-storage-refresh-btn"
            onClick={() => { void refreshStorage() }}
          >
            {S.settings_storage_refresh || 'Inspect'}
          </Button>
          <Button
            size="small"
            loading={compacting}
            data-testid="settings-storage-dry-run-btn"
            onClick={() => { void runCompact(true) }}
          >
            {S.settings_storage_dry_run || 'Estimate'}
          </Button>
          <Popconfirm
            title={S.settings_storage_compact_confirm || 'Create a snapshot backup and compact SQLite databases now?'}
            okText={S.confirm_ok || 'OK'}
            cancelText={S.confirm_cancel || 'Cancel'}
            onConfirm={() => { void runCompact(false) }}
          >
            <Button
              size="small"
              type="primary"
              loading={compacting}
              data-testid="settings-storage-compact-btn"
            >
              {S.settings_storage_compact || 'Backup & Compact'}
            </Button>
          </Popconfirm>
        </Space>
      </div>
      <Text type="secondary" className="mt-1 block !text-xs">
        {storage
          ? (S.settings_storage_summary || 'Total disk: {total} · Reclaimable freelist/WAL: {reclaimable}')
              .replace('{total}', formatBytes(storage.total_disk_bytes))
              .replace('{reclaimable}', formatBytes(storage.total_reclaimable_bytes))
          : (S.settings_storage_desc || 'Inspect SQLite disk footprint, WAL files, and free pages before running safe VACUUM compaction.')}
      </Text>
      {dbEntries.length > 0 ? (
        <div className="mt-2 flex flex-wrap gap-2 text-xs">
          {dbEntries.map((db) => (
            <span
              key={db.name}
              className="rounded-md border border-[var(--border)] px-2 py-0.5 opacity-85"
              data-testid={`settings-storage-db-${db.name}`}
            >
              {db.name}: {formatBytes(db.total_disk_bytes)}
              {db.reclaimable_bytes > 0 ? ` (${formatBytes(db.reclaimable_bytes)})` : ''}
            </span>
          ))}
        </div>
      ) : null}
      {statusNote ? (
        <Text className="mt-1.5 block !text-xs font-medium">{statusNote}</Text>
      ) : null}
    </div>
  )
}
