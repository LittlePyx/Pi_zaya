import { useState } from 'react'
import { Alert, Button, Input, Modal, Space, Typography, message } from 'antd'
import { settingsApi } from '../../api/settings'
import type { ApiResponseError } from '../../api/client'
import { useT } from '../../i18n'

function parseTerms(text: string) {
  const seen = new Set<string>()
  const groups: string[][] = []
  for (const [i, row] of text.split('\n').entries()) {
    if (!row.trim()) continue
    const group = row.normalize('NFKC').split('|').map(word => word.trim().replace(/\s+/g, ' '))
    const valid = group.every(word => {
      const key = word.toLowerCase()
      if (seen.has(key) || word.length < 2 || word.length > 80 || !/\p{L}/u.test(word) || /[<>]|:\/\//.test(word)) return false
      seen.add(key)
      return true
    })
    if (!valid || group.length < 2 || group.length > 6 || groups.length === 128) return { groups, invalid: i + 1 }
    groups.push(group)
  }
  return { groups, invalid: 0 }
}

export function RetrievalTermsEditor({ disabled }: { disabled: boolean }) {
  const S = useT()
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [revision, setRevision] = useState('')
  const [draft, setDraft] = useState('')
  const [issue, setIssue] = useState('')
  const { groups, invalid } = parseTerms(draft)
  const edit = async () => {
    if (loading) return
    setLoading(true)
    try {
      const result = await settingsApi.retrievalTerms()
      setDraft(result.groups.map(group => group.join(' | ')).join('\n'))
      setRevision(result.revision)
      setIssue('')
      setOpen(true)
    } catch {
      message.error(S.retrieval_terms_read_error)
    } finally {
      setLoading(false)
    }
  }
  const save = async () => {
    if (loading || invalid || !revision) return
    setLoading(true)
    try {
      await settingsApi.saveRetrievalTerms({ revision, groups })
      setOpen(false)
      message.success(S.retrieval_terms_saved)
    } catch (error) {
      const status = (error as ApiResponseError).status
      setIssue(status === 409 ? S.retrieval_terms_conflict : S.retrieval_terms_write_error)
    } finally {
      setLoading(false)
    }
  }
  return <>
    <Button disabled={disabled} loading={loading && !open} onClick={() => void edit()} data-testid="terms-open">
      {S.retrieval_terms_edit}
    </Button>
    <Modal title={S.retrieval_terms_title} open={open} destroyOnHidden
      onCancel={() => !loading && setOpen(false)} maskClosable={false}
      onOk={() => void save()} okText={S.retrieval_terms_save} cancelText={S.retrieval_terms_cancel}
      confirmLoading={loading} okButtonProps={{ disabled: Boolean(invalid) || disabled }}>
      <Space direction="vertical" size="middle" style={{ width: '100%' }}>
        <label htmlFor="local-retrieval-terms">{S.retrieval_terms_help}</label>
        <Input.TextArea id="local-retrieval-terms" value={draft} disabled={loading} autoFocus
          aria-invalid={Boolean(invalid)} aria-describedby="local-terms-status"
          onChange={e => { setDraft(e.target.value); setIssue('') }}
          placeholder={S.retrieval_terms_example} autoSize={{ minRows: 6, maxRows: 13 }} spellCheck={false} />
        <div id="local-terms-status" aria-live="polite">
          {invalid || issue
            ? <Alert type="warning" showIcon message={invalid ? S.retrieval_terms_invalid.replace('{n}', String(invalid)) : issue} />
            : <Typography.Text type="secondary">{groups.length} / 128 · {S.retrieval_terms_clear}</Typography.Text>}
        </div>
      </Space>
    </Modal>
  </>
}
