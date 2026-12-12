import type { ComponentProps, RefObject } from 'react'
import { useFollowAnswer } from './useFollowAnswer'
import { useShallow } from 'zustand/react/shallow'
import { useChatStore } from '../../stores/chatStore'
import { AssistantStreamingMessage } from './AssistantStreamingMessage'

type ScrollContainer = RefObject<HTMLDivElement | null>

export function ActiveAnswer({
  live, scrollRef, ...snapshot
}: ComponentProps<typeof AssistantStreamingMessage> & {
  live: boolean
  scrollRef: ScrollContainer
}) {
  const stream = useChatStore(useShallow(({ generation }) => live && generation ? {
    partial: generation.partial,
    stage: generation.stage,
    trace: generation.researchTrace,
    agentTrace: generation.agentTrace,
    agentSourceSummary: generation.agentSourceSummary,
    answerContract: generation.answerContract,
  } : null))
  useFollowAnswer(scrollRef, stream?.partial ?? snapshot.partial)
  if (live && !stream) return null
  return <AssistantStreamingMessage {...snapshot} {...stream} />
}
