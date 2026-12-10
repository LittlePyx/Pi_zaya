import { App, Button, Upload, Typography } from 'antd'
import { BookOutlined, UploadOutlined } from '@ant-design/icons'
import { validateLibraryPdfFile } from './uploadPdfValidation'
import './LibraryUploadIntake.css'

const { Dragger } = Upload
const { Text } = Typography

type LibraryUploadIntakeProps = {
  S: Record<string, string>
  uploadLocked: boolean
  uploadDraftCount: number
  showUploadWorkbench: boolean
  lockedMessage: string
  showOnboardingSample: boolean
  onAddDrafts: (files: File[]) => void
  onAddSample: () => void
  onToggleWorkbench: () => void
}

export function LibraryUploadIntake({
  S,
  uploadLocked,
  uploadDraftCount,
  showUploadWorkbench,
  lockedMessage,
  showOnboardingSample,
  onAddDrafts,
  onAddSample,
  onToggleWorkbench,
}: LibraryUploadIntakeProps) {
  const { message } = App.useApp()

  return (
    <section className="kb-lib-workbench-section kb-lib-workbench-section-upload">
      <div className="kb-lib-section-head">
        <div className="kb-lib-section-copy">
          <Text className="kb-lib-section-title">{S.lib_upload_title}</Text>
        </div>
      </div>

      <Dragger
        multiple
        accept=".pdf"
        disabled={uploadLocked}
        showUploadList={false}
        className={`kb-lib-upload-dropzone${uploadLocked ? ' is-locked' : ''}`}
        beforeUpload={async (file) => {
          const check = await validateLibraryPdfFile(file as File)
          if (!check.ok) {
            const fname = String(file.name || '')
            const template = check.reason === 'corrupted_pdf'
              ? (S.lib_upload_corrupted_pdf || S.lib_upload_invalid_pdf)
              : S.lib_upload_invalid_pdf
            message.warning(template.replace('{name}', fname))
            return Upload.LIST_IGNORE
          }
          onAddDrafts([file as File])
          return Upload.LIST_IGNORE
        }}
      >
        <div className="kb-lib-upload-dropzone-copy">
          <UploadOutlined className="kb-lib-upload-dropzone-icon" />
          <Text className="kb-lib-upload-dropzone-title">{S.lib_upload_drop_hint}</Text>
          <Text type="secondary" className="kb-lib-upload-dropzone-note">{S.lib_upload_click_hint}</Text>
        </div>
      </Dragger>

      {showOnboardingSample && uploadDraftCount === 0 ? (
        <div className="kb-lib-onboarding-sample" data-testid="library-onboarding-sample">
          <div>
            <Text className="kb-lib-onboarding-sample-title">{S.lib_onboarding_sample_title}</Text>
            <Text type="secondary" className="kb-lib-onboarding-sample-desc">
              {S.lib_onboarding_sample_desc}
            </Text>
          </div>
          <Button
            icon={<BookOutlined />}
            disabled={uploadLocked}
            onClick={onAddSample}
          >
            {S.lib_onboarding_sample_action}
          </Button>
        </div>
      ) : null}

      {(uploadDraftCount > 0 || uploadLocked) ? (
        <div className="kb-lib-upload-meta">
          {uploadDraftCount > 0 ? (
            <div className="kb-lib-upload-meta-main">
              <span className="kb-lib-upload-count">{S.lib_workbench_draft_count.replace('{n}', String(uploadDraftCount))}</span>
              <Button className="kb-lib-action-quiet" onClick={onToggleWorkbench}>
                {showUploadWorkbench ? S.lib_workbench_hide_queue : S.lib_workbench_upload_queue}
              </Button>
            </div>
          ) : null}
          {uploadLocked ? (
            <Text type="secondary" className="kb-lib-upload-inline-note">
              {lockedMessage}
            </Text>
          ) : null}
        </div>
      ) : null}
    </section>
  )
}
