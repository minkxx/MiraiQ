import {
	ArrowDownWideNarrow,
	Brain,
	LayoutGrid,
	List,
	LoaderCircle,
	RefreshCw,
	Shuffle,
	X,
} from "lucide-react";
import { lazy, Suspense } from "react";
import type { Anime, Filters } from "@/lib/api";
import { NAMES } from "@/lib/models";
import { closeDetail, go } from "@/lib/navigation";
import { getPrefs } from "@/lib/prefs";
import { Hero, Posters } from "./Artwork";
import { DEFAULTS, FilterSheet } from "./Filters";
import { Modes } from "./Modes";
import { useDiscovery } from "./useDiscovery";

const Detail = lazy(() => import("./Detail"));
export function Discover({
	model,
	onModel,
	user,
	mode,
	refId,
	detail,
}: {
	model: string;
	onModel: (id: string) => void;
	user: string;
	mode: string;
	refId?: number;
	detail?: number;
}) {
	const {
		items,
		error,
		loading,
		filters,
		apply,
		list,
		toggleView,
		setSeed,
		sortable,
		sort,
		needsRef,
		act,
		retry,
	} = useDiscovery({ user, model, mode, refId });
	const close = () => closeDetail(user, mode, refId);
	const similar = (id: number) => go(user, "similar", id);
	const chips: [string, Partial<Filters>][] = [
		...(
			[
				"include_genres",
				"exclude_genres",
				"include_tags",
				"exclude_tags",
				"formats",
			] as const
		).flatMap((k) =>
			filters[k].map((v): [string, Partial<Filters>] => [
				k.startsWith("exclude") ? `Not ${v}` : v,
				{ [k]: filters[k].filter((x) => x !== v) },
			]),
		),
		...(filters.year_min
			? [
					[`From ${filters.year_min}`, { year_min: null }] as [
						string,
						Partial<Filters>,
					],
				]
			: []),
		...(filters.year_max
			? [
					[`Until ${filters.year_max}`, { year_max: null }] as [
						string,
						Partial<Filters>,
					],
				]
			: []),
	];
	const prefs = getPrefs();
	const titleOf = (a: Anime) =>
		(prefs.title === "romaji"
			? a.title_romaji
			: prefs.title === "native"
				? a.title_native
				: null) ?? a.display_title;

	return (
		<main className="wrap discovery">
			{loading && !items.length && (
				<div
					className="hero placeholder motion-safe:animate-pulse"
					role="status"
				>
					<LoaderCircle className="motion-safe:animate-spin" />
					Preparing recommendations for {user}…
				</div>
			)}
			{items.length > 0 && (
				<Hero
					key={mode}
					items={items.slice(0, 5)}
					titleOf={titleOf}
					similar={similar}
				/>
			)}
			<Modes mode={mode} user={user} refId={refId} />
			<div className="toolbar">
				<h2>
					{mode === "similar" && refId ? `Like #${refId}` : "Recommendations"}{" "}
					<small>{loading ? "Updating…" : items.length}</small>
				</h2>
				<div className="tools">
					{mode === "surprise" && (
						<button
							type="button"
							onClick={() => setSeed(Math.floor(Math.random() * 1e6))}
						>
							<Shuffle />
							Shuffle
						</button>
					)}
					<FilterSheet
						planning={mode === "planning"}
						ranked={sort === "predicted"}
						value={filters}
						onApply={apply}
					/>
					{sortable && (
						<label>
							<ArrowDownWideNarrow />
							<select
								aria-label="Sort by"
								value={sort}
								onChange={(e) =>
									apply({ ...filters, sort: e.target.value as Filters["sort"] })
								}
							>
								<option value="predicted">Your score</option>
								<option value="community">Community</option>
								<option value="difference">Score gap</option>
							</select>
						</label>
					)}
					<label className="model-picker">
						<Brain />
						<select
							aria-label="Recommendation model"
							value={model}
							onChange={(e) => onModel(e.target.value)}
						>
							<option value="auto">Auto</option>
							{Object.entries(NAMES).map(([id, label]) => (
								<option key={id} value={id}>
									{label}
								</option>
							))}
						</select>
					</label>
					<button
						type="button"
						title="Refresh data and retrain"
						aria-label="Refresh data and retrain"
						disabled={loading}
						onClick={() => retry(true)}
					>
						<RefreshCw />
					</button>
					<button
						type="button"
						title={list ? "Grid view" : "List view"}
						aria-label={list ? "Grid view" : "List view"}
						onClick={toggleView}
					>
						{list ? <LayoutGrid /> : <List />}
					</button>
				</div>
			</div>
			<div className="chips">
				{chips.map(([text, patch]) => (
					<button
						type="button"
						key={text + Object.keys(patch)[0]}
						aria-label={`Remove filter ${text}`}
						onClick={() => apply({ ...filters, ...patch })}
					>
						{text}
						<X size={14} />
					</button>
				))}
				{JSON.stringify(filters) !== JSON.stringify(DEFAULTS) && (
					<button type="button" onClick={() => apply(DEFAULTS)}>
						Reset filters
					</button>
				)}
			</div>
			{needsRef && (
				<form
					className="reference"
					onSubmit={(e) => {
						e.preventDefault();
						similar(Number(new FormData(e.currentTarget).get("id")));
					}}
				>
					<input
						type="number"
						name="id"
						min="1"
						required
						aria-label="AniList anime ID"
						placeholder="AniList anime ID"
					/>
					<button className="primary" type="submit">
						Find similar
					</button>
				</form>
			)}
			{error && (
				<div role="alert" className="notice">
					{error}
					<button type="button" className="primary" onClick={() => retry()}>
						Try again
					</button>
				</div>
			)}
			{!needsRef && !loading && !error && !items.length && (
				<p className="notice">
					No matches. Try fewer filters or choose another mode.
				</p>
			)}
			<Posters
				items={items}
				list={list}
				dense={prefs.dense}
				titleOf={titleOf}
				similar={similar}
				act={act}
			/>
			{detail && (
				<Suspense
					fallback={
						<div className="notice" role="status">
							Loading details…
						</div>
					}
				>
					<Detail
						model={model}
						key={detail}
						user={user}
						id={detail}
						anime={items.find((a) => a.id === detail)}
						semantic={filters.semantic}
						onClose={close}
						onSimilar={() => go(user, "similar", detail)}
						onFeedback={(action) => {
							const anime = items.find((a) => a.id === detail);
							if (!anime) return;
							act(anime, action);
							if (action === "hide") close();
						}}
					/>
				</Suspense>
			)}
		</main>
	);
}
