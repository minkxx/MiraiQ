const API_BASE =
	import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:5000/api/v1";

async function request(path: string, options: RequestInit = {}) {
	const res = await fetch(`${API_BASE}${path}`, {
		headers: {
			"Content-Type": "application/json",
			...options.headers,
		} as Record<string, string>,
		...options,
	});

	if (!res.ok) {
		let message = `Request failed: ${res.status}`;
		try {
			const error = await res.json();
			if (error && typeof error === "object" && "error" in error) {
				message = (error as { error: string }).error;
			}
		} catch {
			// ignore parse errors
		}
		throw new Error(message);
	}

	return res.json();
}

export type UserInfo = {
	exists?: boolean;
	total_user_entries?: number;
	synced_at?: string;
	available_models?: string[];
	model?: boolean;
	[key: string]: unknown;
};

export type TrainResult = {
	model?: string;
	train_rmse?: number;
	cv_rmse?: number;
	n_samples?: number;
	n_features?: number;
	[key: string]: unknown;
};

export type RecommendResult = {
	model?: string;
	count?: number;
	recommendations?: unknown[];
};

export const api = {
	health: () => request("/health"),
	syncUser: (username: string, force = false) =>
		request(`/users/${encodeURIComponent(username)}/sync`, {
			method: "POST",
			body: JSON.stringify({ force }),
		}),
	userInfo: (username: string) =>
		request(`/users/${encodeURIComponent(username)}/info`),
	listModels: (username: string) =>
		request(`/users/${encodeURIComponent(username)}/models`),
	trainModel: (username: string, body: Record<string, unknown>) =>
		request(`/users/${encodeURIComponent(username)}/train`, {
			method: "POST",
			body: JSON.stringify(body),
		}),
	recommend: (username: string, body: Record<string, unknown>) =>
		request(`/users/${encodeURIComponent(username)}/recommend`, {
			method: "POST",
			body: JSON.stringify(body),
		}),
};
