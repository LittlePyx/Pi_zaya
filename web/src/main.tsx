import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { installUserIssueReporter } from './userIssueReporter'
import './styles/index.css'
import './styles/evidenceWorkspaces.css'
import './styles/citeShelf.css'
import './styles/citeShelfItems.css'
import './styles/chat.css'
import './styles/chatMessages.css'
import './styles/library.css'
import './styles/settingsAndLibraryResponsive.css'
import './styles/auth.css'
import './styles/researchNotes.css'
import './styles/readerToolbarSync.css'

installUserIssueReporter()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
