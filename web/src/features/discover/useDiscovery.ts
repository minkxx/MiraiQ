import * as React from "react";
import { toast } from "sonner";
import { useUpdatePicture } from "@/components/Profile";
import {
	type Anime,
	type Filters,
	feedback,
	type Query,
	recommend,
} from "@/lib/api";
import { getListView, remember, saveListView } from "@/lib/prefs";
import { DEFAULTS } from "./Filters";

function saved(): Filters {
	try {
		return {
			...DEFAULTS,
			...JSON.parse(localStorage.getItem("miraiq:filters") ?? "{}"),
		};
	} catch {
		return DEFAULTS;
	}
}

export function useDiscovery({
	model,
	user,
	mode,
	refId,
}: {
	model: string;
	user: string;
	mode: string;
	refId?: number;
}) {
	const updatePicture = useUpdatePicture();
	const [items, setItems] = React.useState<Anime[]>([]);
	const [error, setError] = React.useState("");
	const [loading, setLoading] = React.useState(true);
	const [attempt, setAttempt] = React.useState(0);
	const [filters, setFilters] = React.useState(saved);
	const [seed, setSeed] = React.useState(1);
	const refresh = React.useRef(false);
	const sortable = mode === "for-you" || mode === "planning";
	const sort = sortable ? filters.sort : "predicted";

	function apply(next: Filters) {
		setFilters(next);
		try {
			localStorage.setItem("miraiq:filters", JSON.stringify(next));
		} catch {
			// storage can be unavailable; filters still apply for this visit
		}
	}

	const [list, setList] = React.useState(getListView);
	function toggleView() {
		setList(!list);
		saveListView(!list);
	}
	const needsRef = mode === "similar" && !refId;

	// biome-ignore lint/correctness/useExhaustiveDependencies: attempt triggers a retry
	React.useEffect(() => {
		let stale = false;
		setError("");
		if (needsRef) {
			setItems([]);
			return setLoading(false);
		}
		setLoading(true);
		const query: Query = {
			...filters,
			model,
			mode,
			sort,
			diversity: sort === "predicted" ? filters.diversity : 0,
			include_planning: mode === "planning" || filters.include_planning,
			similar_to: mode === "similar" ? refId : undefined,
			seed: mode === "surprise" ? seed : undefined,
		};
		const force = refresh.current;
		refresh.current = false;
		recommend(user, query, force)
			.then((r) => {
				remember(user);
				if (!stale) {
					setItems(r.recommendations);
					if (r.profile) updatePicture(r.profile);
				}
			})
			.catch((e: Error) => {
				if (!stale) {
					setItems([]);
					setError(e.message);
				}
			})
			.finally(() => !stale && setLoading(false));
		return () => {
			stale = true;
		};
	}, [
		updatePicture,
		user,
		model,
		mode,
		refId,
		needsRef,
		attempt,
		filters,
		sort,
		seed,
	]);

	async function act(anime: Anime, action: "more" | "hide" | "undo") {
		try {
			await feedback(user, anime.id, action);
			if (action === "undo") {
				setAttempt((n) => n + 1);
				toast("Feedback removed");
				return;
			}
			if (action === "hide")
				setItems((list) => list.filter((a) => a.id !== anime.id));
			toast(
				action === "hide"
					? `Hidden: ${anime.display_title}`
					: `Preferring titles like ${anime.display_title}`,
				{
					action: {
						label: "Undo",
						onClick: () =>
							feedback(user, anime.id, "undo")
								.then(() => setAttempt((n) => n + 1))
								.catch((e: Error) => toast.error(e.message)),
					},
				},
			);
		} catch (e) {
			toast.error((e as Error).message);
		}
	}

	return {
		items,
		error,
		loading,
		filters,
		apply,
		list,
		toggleView,
		seed,
		setSeed,
		sortable,
		sort,
		needsRef,
		act,
		retry(force = false) {
			refresh.current = force;
			setAttempt((n) => n + 1);
		},
	};
}
