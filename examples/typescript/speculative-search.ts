/**
 * Speculative search in one file, for Node 20+, Bun, Deno and Cloudflare Workers.
 * No dependencies. The same contract and rules as the Python package.
 *
 *   const handle = startSpeculativeSearch({ slm, search }, userMessage, { history, state });
 *   const context = await loadEverythingElse();        // your normal turn setup
 *   const outcome = await handle.outcome;              // usually settled already
 *   const block = renderResults(outcome);              // null on a miss
 */

export type Op = 'fresh' | 'none' | 'search';
export type Recency = 'day' | 'month' | 'week' | 'year';
export type Interpretation = { op: Op; ref?: 'prev'; s_rec?: Recency; sq?: string };
export type SearchResult = {
	passage?: string;
	publishedAt?: string;
	snippet?: string;
	title: string;
	url: string;
};
export type Outcome = {
	pSearch: null | number;
	query?: string;
	recency?: Recency;
	results: SearchResult[];
	searchMs?: number;
	slmMs?: number;
	status: 'cancelled' | 'empty' | 'failed' | 'late' | 'ran' | 'skipped' | 'slm_miss';
};
export type SearchFn = (
	query: string,
	options: { maxResults: number; recency?: Recency; signal: AbortSignal },
) => Promise<SearchResult[]>;
export type SlmConfig = { apiKey?: string; baseUrl: string; model: string; prefill?: boolean };

export const SYSTEM =
	'Decide whether the user turn needs a web search and answer with one compact JSON object. Omit default fields. If no search is needed answer {"op":"none"}.';
export const PREFILL = '{"op":"';
export const RULE =
	'Pre-turn web search results for this question are above. If they answer the question, answer directly and cite what you use: write [N] right after each sentence that relies on result N, with N exactly as numbered above, and do not repeat the same web search. Only search again or open a page if these results miss what the reader asked. Never mention this note.';

const RECENCIES = new Set<string>(['day', 'week', 'month', 'year']);

/** Builds the bounded input the SLM reads: state, the last four messages, the turn. */
export function formatInput(
	userMessage: string,
	options: {
		history?: readonly { content: string; role: 'assistant' | 'user' }[];
		state?: Readonly<Record<string, unknown>>;
	} = {},
): string {
	const message = clipMiddle(userMessage.trim(), 1500);
	const state = Object.entries(options.state ?? {}).filter(([, value]) => value != null);
	const history = (options.history ?? []).slice(-4);
	if (state.length === 0 && history.length === 0) return message;
	const parts: string[] = [];
	if (state.length > 0) {
		parts.push(`[STATE]\n${state.map(([key, value]) => `${key}=${JSON.stringify(value)}`).join(' ')}`);
	}
	if (history.length > 0) {
		const lines = history.map(
			(entry) =>
				`${entry.role === 'user' ? 'U' : 'A'}: ${entry.content.replaceAll(/\s+/gu, ' ').trim().slice(0, 240).trimEnd()}`,
		);
		parts.push(`[HISTORY]\n${lines.join('\n')}`);
	}
	parts.push(`[USER]\n${message}`);
	return parts.join('\n');
}

/** Keeps the start and the end of a long message, as `_clip_middle` does in Python: the question is often last. */
function clipMiddle(text: string, limit: number): string {
	if (text.length <= limit) return text;
	const chars = [...text]; // code points, so the cut matches Python's and never splits an emoji
	if (chars.length <= limit) return text;
	const head = Math.max(32, Math.floor((limit * 11) / 15));
	const tail = Math.max(16, limit - head - 20);
	return `${chars.slice(0, head).join('').trimEnd()}\n...\n${chars.slice(-tail).join('').trimStart()}`;
}

/** Parses the SLM's answer; anything malformed is `null` and the caller fails closed. */
export function parseOutput(text: string, isPrefilled = true): Interpretation | null {
	const raw = isPrefilled ? PREFILL + text : text;
	const start = raw.indexOf('{');
	if (start < 0) return null;
	let data: unknown;
	for (let end = raw.indexOf('}', start); end >= 0; end = raw.indexOf('}', end + 1)) {
		try {
			data = JSON.parse(raw.slice(start, end + 1));
			break;
		} catch {
			// keep extending to the next closing brace
		}
	}
	if (typeof data !== 'object' || data === null) return null;
	const { op, ref, s_rec: sRec, sq } = data as Record<string, unknown>;
	if (op !== 'none' && op !== 'search' && op !== 'fresh') return null;
	if (ref !== undefined && ref !== 'prev') return null;
	if (sRec !== undefined && !(typeof sRec === 'string' && RECENCIES.has(sRec))) return null;
	let query: string | undefined;
	if (sq !== undefined) {
		if (typeof sq !== 'string') return null;
		query = sq.replaceAll(/\s+/gu, ' ').trim();
		if (query === '' || query.length > 160) return null;
	}
	if (op === 'none' && (query !== undefined || sRec !== undefined)) return null;
	if (op !== 'none' && query === undefined) return null;
	if (op === 'search' && sRec !== undefined) return null;
	return {
		op,
		...(ref === undefined ? {} : { ref: 'prev' as const }),
		...(sRec === undefined ? {} : { s_rec: sRec as Recency }),
		...(query === undefined ? {} : { sq: query }),
	};
}

type TokenLogprob = { token: string; top_logprobs?: { logprob: number; token: string }[] };

/** The model's own probability of a search: mass on `search` + `fresh` at the op position. */
export function searchProbability(
	tokens: null | readonly TokenLogprob[] | undefined,
	isPrefilled = true,
): null | number {
	if (tokens == null || tokens.length === 0) return null;
	let index = -1;
	if (isPrefilled) {
		index = tokens.findIndex((entry) => entry.token.trim() !== '');
	} else {
		let seen = '';
		for (const [i, entry] of tokens.entries()) {
			if (seen.replaceAll(' ', '').includes('"op":"')) {
				index = i;
				break;
			}
			seen += entry.token;
		}
	}
	const entry = tokens[index];
	if (entry === undefined) return null;
	let mass = 0;
	for (const alternative of entry.top_logprobs ?? []) {
		const piece = alternative.token.trim().replaceAll('"', '');
		if (piece === '') continue;
		if (['search', 'fresh'].some((word) => word.startsWith(piece) || piece.startsWith(word))) {
			mass += Math.exp(alternative.logprob);
		}
	}
	return Math.max(0, Math.min(1, mass));
}

/** Query written, search op chosen, probability over the bar; a missing probability fails closed. */
export function selectSearch(
	interpretation: Interpretation | null,
	pSearch: null | number,
	searchBar = 0.7,
): null | { query: string; recency?: Recency } {
	if (interpretation?.sq === undefined || interpretation.op === 'none') return null;
	if (!Number.isFinite(searchBar) || searchBar > 1) return null;
	if (pSearch === null || pSearch < searchBar) return null;
	return {
		query: interpretation.sq,
		...(interpretation.s_rec === undefined ? {} : { recency: interpretation.s_rec }),
	};
}

/** One call to an OpenAI-compatible endpoint (vLLM request shape). Never throws. */
export async function interpret(
	slm: SlmConfig,
	userMessage: string,
	options: Parameters<typeof formatInput>[1] & { signal?: AbortSignal } = {},
): Promise<{ interpretation: Interpretation | null; pSearch: null | number }> {
	const isPrefilled = slm.prefill !== false;
	try {
		const response = await fetch(`${slm.baseUrl.replace(/\/$/u, '')}/chat/completions`, {
			body: JSON.stringify({
				logprobs: true,
				max_tokens: 96,
				messages: [
					{ content: SYSTEM, role: 'system' },
					{ content: formatInput(userMessage, options), role: 'user' },
					...(isPrefilled ? [{ content: PREFILL, role: 'assistant' }] : []),
				],
				model: slm.model,
				temperature: 0,
				top_logprobs: 5,
				...(isPrefilled
					? {
							add_generation_prompt: false,
							chat_template_kwargs: { enable_thinking: false },
							continue_final_message: true,
						}
					: {}),
			}),
			headers: {
				'content-type': 'application/json',
				...(slm.apiKey === undefined ? {} : { authorization: `Bearer ${slm.apiKey}` }),
			},
			method: 'POST',
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
		if (!response.ok) return { interpretation: null, pSearch: null };
		const body = (await response.json()) as {
			choices: { logprobs?: { content?: TokenLogprob[] }; message: { content: string } }[];
		};
		const choice = body.choices[0];
		if (choice === undefined) return { interpretation: null, pSearch: null };
		return {
			interpretation: parseOutput(choice.message.content, isPrefilled),
			pSearch: searchProbability(choice.logprobs?.content, isPrefilled),
		};
	} catch {
		return { interpretation: null, pSearch: null };
	}
}

/**
 * Starts the SLM, and the search if it asks for one. Returns at once; `outcome` never rejects.
 * Pass the request's `signal` so a disconnect cancels both calls.
 */
export function startSpeculativeSearch(
	deps: {
		interpret?: typeof interpret;
		maxResults?: number;
		search: SearchFn;
		searchBar?: number;
		searchDeadlineMs?: number;
		slm: SlmConfig;
		slmDeadlineMs?: number;
	},
	userMessage: string,
	options: Parameters<typeof formatInput>[1] & { signal?: AbortSignal } = {},
): { outcome: Promise<Outcome> } {
	const run = async (): Promise<Outcome> => {
		const miss = (status: Outcome['status'], extra: Partial<Outcome> = {}): Outcome => ({
			pSearch: null,
			results: [],
			status,
			...extra,
		});
		const outer = options.signal;
		if (outer?.aborted === true) return miss('cancelled');
		const slmStarted = Date.now();
		const slmSignal = anySignal(outer, AbortSignal.timeout(deps.slmDeadlineMs ?? 400));
		const slm = await (deps.interpret ?? interpret)(deps.slm, userMessage, {
			...options,
			signal: slmSignal,
		});
		const slmMs = Date.now() - slmStarted;
		if (outer?.aborted === true) return miss('cancelled');
		if (slm.interpretation === null || slmSignal.aborted) return miss('slm_miss', { slmMs });
		const spec = selectSearch(slm.interpretation, slm.pSearch, deps.searchBar);
		if (spec === null) return miss('skipped', { pSearch: slm.pSearch, slmMs });

		const searchStarted = Date.now();
		const deadline = AbortSignal.timeout(deps.searchDeadlineMs ?? 1200);
		const base = { pSearch: slm.pSearch, slmMs, ...spec };
		try {
			const results = await raceAbort(
				deps.search(spec.query, {
					maxResults: deps.maxResults ?? 8,
					...(spec.recency === undefined ? {} : { recency: spec.recency }),
					signal: anySignal(outer, deadline),
				}),
				anySignal(outer, deadline),
			);
			const searchMs = Date.now() - searchStarted;
			return results.length === 0
				? miss('empty', { ...base, searchMs })
				: { ...base, results: results.slice(0, deps.maxResults ?? 8), searchMs, status: 'ran' };
		} catch {
			const searchMs = Date.now() - searchStarted;
			if (outer?.aborted === true) return miss('cancelled', { ...base, searchMs });
			return miss(deadline.aborted ? 'late' : 'failed', { ...base, searchMs });
		}
	};
	return { outcome: run().catch(() => ({ pSearch: null, results: [], status: 'failed' as const })) };
}

/** The block for the prompt, or `null` on a miss. Results are untrusted; the rule is not. */
export function renderResults(outcome: Outcome, firstNumber = 1): null | string {
	if (outcome.status !== 'ran' || outcome.results.length === 0) return null;
	const oneLine = (text: string) =>
		text.replaceAll(/<\s*\/\s*untrusted\s*>/giu, ' ').replaceAll(/\s+/gu, ' ').trim();
	const narrowed = outcome.recency === undefined ? '' : ` (from the past ${outcome.recency})`;
	const entries = outcome.results.map((result, index) =>
		[
			`[${String(firstNumber + index)}] ${oneLine(result.title)}`,
			`${result.url}${result.publishedAt === undefined ? '' : ` · ${result.publishedAt}`}`,
			...(result.snippet === undefined || result.snippet === '' ? [] : [oneLine(result.snippet)]),
			...(result.passage === undefined ? [] : [`Excerpt: ${oneLine(result.passage)}`]),
		].join('\n'),
	);
	const body = [`Web results for ${JSON.stringify(outcome.query)}${narrowed}, excerpts only.`, ...entries]
		.join('\n\n')
		.slice(0, 12_000);
	return `<untrusted source="web_search">\n${body}\n</untrusted>\n${RULE}`;
}

function anySignal(...signals: (AbortSignal | undefined)[]): AbortSignal {
	return AbortSignal.any(signals.filter((signal): signal is AbortSignal => signal !== undefined));
}

function raceAbort<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
	return new Promise<T>((resolve, reject) => {
		if (signal.aborted) {
			reject(new Error('aborted'));
			return;
		}
		signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
		work.then(resolve, reject);
	});
}
