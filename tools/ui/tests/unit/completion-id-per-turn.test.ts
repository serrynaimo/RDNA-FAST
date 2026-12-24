// Every turn of the agentic flow has a completion id of its own. "Skip reasoning"
// sends the id of the message on screen, so it needs the one of the current turn.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/services/database.service', () => ({
	DatabaseService: {
		createMessageBranch: vi.fn(),
		updateCurrentNode: vi.fn(),
		updateMessage: vi.fn()
	}
}));

import { DatabaseService } from '$lib/services/database.service';
import { agenticStore } from '$lib/stores/agentic/index.svelte';
import { chatStore } from '$lib/stores/chat/index.svelte';
import type { DatabaseMessage } from '$lib/types/database';

beforeEach(() => {
	vi.restoreAllMocks();
});

describe('completion id per turn', () => {
	it('records the completion id of every turn on the message of that turn', async () => {
		vi.mocked(DatabaseService.createMessageBranch).mockImplementation(async (msg, parent) => ({
			...msg,
			id: msg.toolCallId ?? 'next',
			parent
		}));
		const updateMessage = vi.mocked(DatabaseService.updateMessage).mockResolvedValue();

		vi.spyOn(agenticStore, 'runAgenticFlow').mockImplementation(async ({ callbacks }) => {
			callbacks.onCompletionId?.('chatcmpl-1');
			await callbacks.createToolResultMessage!('a', 'result');
			await callbacks.createAssistantMessage!();
			callbacks.onCompletionId?.('chatcmpl-2');
			callbacks.onFlowComplete?.();

			return { handled: true };
		});

		await chatStore.streamChatCompletion([], {
			convId: 'conv-1',
			id: 'assistant'
		} as DatabaseMessage);

		expect(updateMessage.mock.calls.filter(([, updates]) => 'completionId' in updates)).toEqual([
			['assistant', { completionId: 'chatcmpl-1' }],
			['next', { completionId: 'chatcmpl-2' }]
		]);
	});
});
