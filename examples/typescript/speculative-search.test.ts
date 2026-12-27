import { expect, test } from 'bun:test';

import {
	formatInput,
	type Interpretation,
	parseOutput,
	renderResults,
	searchProbability,
	selectSearch,
	startSpeculativeSearch,
} from './speculative-search';

const slm = { baseUrl: 'http://slm/v1', model: 'search-slm' };
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const HIT = [{ snippet: 's', title: 't', url: 'https://example.com' }];
const wants: Interpretation = { op: 'fresh', s_rec: 'month', sq: 'nvidia earnings 2026' };
const fakeSlm =
	(interpretation: Interpretation | null, pSearch: null | number = 0.99, ms = 5) =>
	async () => {
		await sleep(ms);
		return { interpretation, pSearch };
	};

test('contract matches the Python package', () => {
	expect(formatInput('  hi  ')).toBe('hi');
	expect(
		formatInput('and now?', {
			history: [{ content: 'nvidia?', role: 'user' }],
			state: { date: '2026-12-08' },
		}),
	).toBe('[STATE]\ndate="2026-12-08"\n[HISTORY]\nU: nvidia?\n[USER]\nand now?');
	expect(parseOutput('none"}')).toEqual({ op: 'none' });
	expect(parseOutput('fresh","ref":"prev","sq":"a  b","s_rec":"week"} extra')).toEqual({
		op: 'fresh',
		ref: 'prev',
		s_rec: 'week',
		sq: 'a b',
	});
	for (const bad of ['search"}', 'none","sq":"x"}', 'search","sq":"x","s_rec":"day"}', 'what"}']) {
		expect(parseOutput(bad)).toBeNull();
	}
	const tokens = [
		{
			token: 'fresh',
			top_logprobs: [
				{ logprob: Math.log(0.6), token: 'fresh' },
				{ logprob: Math.log(0.3), token: 'search' },
				{ logprob: Math.log(0.1), token: 'none' },
			],
		},
	];
	expect(searchProbability(tokens)).toBeCloseTo(0.9);
	expect(searchProbability(null)).toBeNull();
	expect(selectSearch(wants, null)).toBeNull();
	expect(selectSearch(wants, 0.69)).toBeNull();
	expect(selectSearch(wants, 0.7)).toEqual({ query: 'nvidia earnings 2026', recency: 'month' });
});

test('a long message keeps its start and its end, cut where Python cuts it', () => {
	const question = 'what does it cost today?';
	const clipped = formatInput(`${'🌍'.repeat(2000)} ${question}`);
	expect(clipped).toBe(`${'🌍'.repeat(1100)}\n...\n${'🌍'.repeat(380 - question.length - 1)} ${question}`);
	expect(formatInput('🌍'.repeat(1500))).toBe('🌍'.repeat(1500));
});

test('hit, skip and every miss', async () => {
	const calls: string[] = [];
	const search = async (query: string) => {
		calls.push(query);
		return HIT;
	};
	const hit = await startSpeculativeSearch({ interpret: fakeSlm(wants), search, slm }, 'q').outcome;
	expect(hit.status).toBe('ran');
	expect(calls).toEqual(['nvidia earnings 2026']);
	expect(renderResults(hit)).toContain('[1] t\nhttps://example.com\ns\n</untrusted>\nPre-turn');

	const skip = await startSpeculativeSearch({ interpret: fakeSlm({ op: 'none' }, 0.01), search, slm }, 'q').outcome;
	expect(skip.status).toBe('skipped');
	expect(renderResults(skip)).toBeNull();
	expect(calls.length).toBe(1);

	const low = await startSpeculativeSearch({ interpret: fakeSlm(wants, null), search, slm }, 'q').outcome;
	expect(low.status).toBe('skipped');

	const broken = await startSpeculativeSearch({ interpret: fakeSlm(null), search, slm }, 'q').outcome;
	expect(broken.status).toBe('slm_miss');

	const late = await startSpeculativeSearch(
		{ interpret: fakeSlm(wants), search: async () => (await sleep(300), HIT), searchDeadlineMs: 30, slm },
		'q',
	).outcome;
	expect(late.status).toBe('late');

	const failed = await startSpeculativeSearch(
		{ interpret: fakeSlm(wants), search: () => Promise.reject(new Error('503')), slm },
		'q',
	).outcome;
	expect(failed.status).toBe('failed');

	const empty = await startSpeculativeSearch({ interpret: fakeSlm(wants), search: async () => [], slm }, 'q').outcome;
	expect(empty.status).toBe('empty');
});

test('a disconnect cancels', async () => {
	const controller = new AbortController();
	const handle = startSpeculativeSearch(
		{ interpret: fakeSlm(wants), search: async () => (await sleep(500), HIT), slm },
		'q',
		{ signal: controller.signal },
	);
	await sleep(30);
	controller.abort();
	expect((await handle.outcome).status).toBe('cancelled');
});
