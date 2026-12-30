const BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:5000/api/v1";

export type Anime = {
	id: number;
	display_title: string;
	title_native: string | null;
	format: string | null;
	season_year: number | null;
	episodes: number | null;
	genres: string[] | null;
	description: string | null;
	cover_image: string | null;
	banner_image: string | null;
	site_url: string | null;
	predicted_score: number;
	community_score: number | null;
	community_score_pred: number | null;
	is_planning: boolean;
	similar_to?: Explanation["matches"];
	title_romaji: string | null;
	title_english: string | null;
	synonyms: string[] | null;
	status: string | null;
	season: string | null;
	duration: number | null;
	tag_ranks: Record<string, number> | null;
	main_studios: string[] | null;
	source: string | null;
	popularity: number | null;
	favourites: number | null;
	relations:
		| {
				id: number;
				relation_type: string;
				title_romaji: string | null;
				title_english: string | null;
		  }[]
		| null;
};

export type Filters = {
	sort: "predicted" | "community" | "difference";
	diversity: number;
	limit: number;
	include_genres: string[];
	exclude_genres: string[];
	include_tags: string[];
	exclude_tags: string[];
	min_tag_rank: number;
	formats: string[];
	year_min: number | null;
	year_max: number | null;
	show_sequels: boolean;
	include_planning: boolean;
	unreleased: boolean;
	include_chinese_korean: boolean;
	semantic: "minilm" | "bge" | null;
};

export type Query = Filters & {
	model: string;
	mode: string;
	similar_to?: number;
	seed?: number;
};

const labelCache = new Map<boolean, Promise<string[]>>();
export function labels(genres: boolean, retry = false) {
	const cached = labelCache.get(genres);
	if (cached && !retry) return cached;
	const request = fetchLabels(genres);
	labelCache.set(genres, request);
	request.catch(() => {
		if (labelCache.get(genres) === request) labelCache.delete(genres);
	});
	return request;
}
async function fetchLabels(genres: boolean): Promise<string[]> {
	const res = await fetch(`${BASE}/tags?genres=${genres}&min_rank=0`);
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new Error(data?.error ?? `Request failed: ${res.status}`);
	return data.labels;
}

async function post<T>(user: string, path: string, body: object): Promise<T> {
	const res = await fetch(`${BASE}/users/${encodeURIComponent(user)}/${path}`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(body),
	});
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new Error(data?.error ?? `Request failed: ${res.status}`);
	return data as T;
}

export type Artwork = { avatar_url: string | null; banner_url: string | null };
export async function profiles(
	users: string[],
	signal: AbortSignal,
): Promise<Record<string, Artwork>> {
	const params = new URLSearchParams();
	for (const user of users) params.append("user", user);
	const res = await fetch(`${BASE}/profiles?${params}`, { signal });
	if (!res.ok) throw new Error("Could not load profiles");
	return res.json();
}
type Recommendations = { recommendations: Anime[]; profile: Artwork };
const cache = new Map<string, Promise<Recommendations>>();

export function recommend(user: string, query: Query, refresh = false) {
	if (refresh) {
		cache.clear();
		labelCache.clear();
	}
	const key = JSON.stringify([user, query]);
	let hit = cache.get(key);
	if (!hit) {
		hit = post<Recommendations>(user, "recommend", {
			...query,

			refresh,
		});
		hit.catch(() => {
			if (cache.get(key) === hit) cache.delete(key);
		});
		cache.set(key, hit);
	}
	return hit;
}

export async function feedback(
	user: string,
	anime_id: number,
	action: "more" | "hide" | "undo",
) {
	await post(user, "feedback", { anime_id, action });
	cache.clear();
}

export type Explanation = {
	title: string;
	score: number;
	estimate: number;
	community: number | null;
	interval: {
		low: number;
		high: number;
		within_one: number;
		count: number;
	} | null;
	features: [string, number, string][];
	preferences: [string, number][];
	components: [string, number, number][];
	matches: {
		watched_media_id: number;
		watched_title: string;
		watched_cover_image: string | null;
		similarity: number;
		watched_score: number | null;
		shared_genres: string[];
		shared_tags: string[];
		shared_studios: string[];
		synopsis_similarity?: number;
	}[];
};

export async function explain(
	user: string,
	id: number,
	model: string,
	semantic: Filters["semantic"],
): Promise<Explanation> {
	const query = new URLSearchParams({ model });
	if (semantic) query.set("semantic", semantic);
	const res = await fetch(
		`${BASE}/users/${encodeURIComponent(user)}/explain/${id}?${query}`,
	);
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new Error(data?.error ?? `Request failed: ${res.status}`);
	return data;
}

export type Info = Artwork & {
	total_user_entries: number;
	rated: number;
	matched: number;
	synced_at: string | null;
	available_models: string[];
	installed_models?: string[];
	benchmarks?: string[];
	training?: Record<string, { selection?: Training["selection"] }>;
};

export type Taste = {
	mean?: number;
	preferences?: { category: string; term: string; weight: number }[];
	drivers: {
		feature: string;
		weight: number;
		description: string;
		is_positive: boolean;
	}[];
};

export async function read<T>(
	user: string,
	path: "info" | "taste" | "feedback",
	model?: string,
): Promise<T> {
	const query = model ? `?model=${encodeURIComponent(model)}&top=100` : "";
	const res = await fetch(
		`${BASE}/users/${encodeURIComponent(user)}/${path}${query}`,
	);
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new Error(data?.error ?? `Request failed: ${res.status}`);
	return data;
}

export type Training = {
	model: string;
	n_samples: number;
	n_rated: number;
	n_features: number;
	cv_rmse: number | null;
	selection?: {
		winner: string;
		rmse: Record<string, number>;
		ensemble_rmse?: number;
		weights?: Record<string, number>;
	};
	taste_drivers: Taste["drivers"];
};

export type Evaluation = {
	baseline_rmse: number;
	best_model: string;
	split: string;
	snapshot: {
		counts?: {
			ratings: number;
			candidates: number;
			missing: number;
			undated: number;
		};
		selections?: { winner: string }[];
		results: Record<string, Record<string, unknown>>;
	};
	comparison: string | null;
};

export async function train(user: string, options: object) {
	const result = await post<Training>(user, "train", options);
	cache.clear();
	return result;
}

export const evaluate = (user: string, options: object) =>
	post<Evaluation>(user, "evaluate", options);

// Data-changing calls: cached recommendations are stale afterwards.
export async function manage<T>(path: string, body: object): Promise<T> {
	const res = await fetch(`${BASE}/${path}`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(body),
	});
	const data = await res.json().catch(() => null);
	if (!res.ok) throw new Error(data?.error ?? `Request failed: ${res.status}`);
	cache.clear();
	labelCache.clear();
	return data;
}

export const health = () => fetch(`${BASE}/health`).then((r) => r.ok);
