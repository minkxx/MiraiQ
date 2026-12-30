import {
	ArrowUpRight,
	ChartNoAxesColumn,
	ChevronDown,
	Orbit,
	SlidersHorizontal,
} from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { Identity, useUpdatePicture } from "@/components/Profile";
import { type Info, read, type Taste } from "@/lib/api";
import { name } from "@/lib/models";
import { SavedAnime } from "./SavedAnime";
import "./taste.css";

type PickTerm = (category: "genre" | "tag", term: string) => void;
type Row = { feature?: string; term: string; weight: number };
function Bars({
	rows,
	pick,
	scale,
}: {
	rows: Row[];
	scale?: number;
	pick?: (term: string) => void;
}) {
	const max = scale ?? Math.max(...rows.map((r) => Math.abs(r.weight)), 0.001);
	return (
		<ul className="mt-4 space-y-3">
			{rows.map(({ term, weight, feature }) => (
				<li key={feature ?? term} className="text-sm">
					<div className="flex items-baseline justify-between gap-3">
						{pick ? (
							<button
								type="button"
								className="inline-flex items-center gap-1 text-left hover:text-(--violet)"
								onClick={() => pick(term)}
							>
								{term}
								<ArrowUpRight size={14} />
							</button>
						) : (
							<span>{term}</span>
						)}
						<span className={weight > 0 ? "text-teal-300" : "text-rose-300"}>
							{weight > 0 ? "+" : ""}
							{weight.toFixed(2)}
						</span>
					</div>
					<div className="mt-1.5 h-1 rounded-full bg-white/5">
						<motion.div
							initial={{ scaleX: 0 }}
							animate={{ scaleX: 1 }}
							className={`h-full origin-left rounded-full ${weight > 0 ? "bg-teal-300" : "bg-rose-300"}`}
							style={{ width: `${(Math.abs(weight) / max) * 100}%` }}
						/>
					</div>
				</li>
			))}
		</ul>
	);
}
function Insights({ taste, onPick }: { taste: Taste; onPick: PickTerm }) {
	const [selected, select] = useState("");
	const categories = ["genre", "tag", "studio"].filter((c) =>
		taste.preferences?.some((p) => p.category === c),
	);
	const category = selected || categories[0];
	const pick =
		category === "genre" || category === "tag"
			? (term: string) => onPick(category, term)
			: undefined;
	const rows = taste.preferences?.filter((p) => p.category === category) ?? [];
	return (
		<>
			{categories.length > 0 ? (
				<>
					<div className="taste-options">
						{categories.map((c) => (
							<button
								type="button"
								key={c}
								aria-pressed={category === c}
								onClick={() => select(c)}
							>
								{c[0].toUpperCase() + c.slice(1)}s
							</button>
						))}
					</div>
					<p>
						You tend to rate titles with{" "}
						<span className="text-teal-300">green</span> traits higher and those
						with <span className="text-rose-300">pink</span> traits lower.{" "}
						{category !== "studio" && "Select a term to explore."}
					</p>
					<Bars key={category} rows={rows.slice(0, 6)} pick={pick} />
					{rows.length > 6 && (
						<details key={`more${category}`}>
							<summary>
								More {category}s ({rows.length - 6})
							</summary>
							<Bars
								rows={rows.slice(6)}
								scale={Math.abs(rows[0].weight) || 1}
								pick={pick}
							/>
						</details>
					)}
				</>
			) : (
				<p>Train a personalized model to see genre and tag preferences.</p>
			)}
		</>
	);
}
export function TastePage({
	model,
	user,
	onDifferent,
	onPick,
}: {
	model: string;
	user: string;
	onDifferent: () => void;
	onPick: PickTerm;
}) {
	const updatePicture = useUpdatePicture();
	const [info, setInfo] = useState<Info>();
	const [taste, setTaste] = useState<Taste>();
	const [error, setError] = useState("");
	const [infoError, setInfoError] = useState("");
	useEffect(() => {
		let stale = false;
		read<Info>(user, "info")
			.then((r) => {
				if (!stale) {
					setInfo(r);
					updatePicture(r);
				}
			})
			.catch((e) => !stale && setInfoError(e.message));
		read<Taste>(user, "taste", model)
			.then((r) => !stale && setTaste(r))
			.catch((e) => !stale && setError(e.message));
		return () => {
			stale = true;
		};
	}, [user, model, updatePicture]);
	return (
		<main className="taste-page">
			<h1 className="sr-only">{user}’s taste</h1>
			<div className="relative">
				<Identity user={user} subtitle="My taste" />
				<dl>
					{[
						["On list", info?.total_user_entries],
						["Rated", info?.rated],
						["Avg. rating", taste?.mean?.toFixed(1)],
					].map(([label, value]) => (
						<div key={label}>
							<dt>{label}</dt>
							<dd>{value ?? "—"}</dd>
						</div>
					))}
				</dl>
			</div>
			{infoError && <p role="alert">{infoError}</p>}
			<div className="grid items-start gap-5 md:grid-cols-2">
				<SavedAnime user={user} />
				<section className="taste-card">
					<h2>
						<ChartNoAxesColumn />
						Rating patterns
					</h2>
					{error ? (
						<p role="alert">{error}</p>
					) : taste ? (
						<Insights taste={taste} onPick={onPick} />
					) : (
						<p role="status">Loading rating patterns…</p>
					)}
					<button
						className="taste-link mt-4"
						type="button"
						onClick={onDifferent}
					>
						<Orbit size={16} />
						Try something different
					</button>
				</section>
			</div>
			<details className="taste-card">
				<summary>
					<SlidersHorizontal size={17} />
					Model &amp; sync details{" "}
					<span className="ml-auto">{name(model)}</span>
					<ChevronDown size={16} />
				</summary>
				{info && (
					<p>
						{info.matched} of {info.rated} ratings matched the catalog.{" "}
						{info.synced_at &&
							`Last synced ${new Date(info.synced_at).toLocaleDateString()}.`}{" "}
						{info.available_models.length > 0 &&
							`Trained models include ${info.available_models.map(name).join(", ")}.`}
					</p>
				)}
				{!!taste?.drivers.length && (
					<>
						<h3 className="mt-5 font-semibold">What influences predictions</h3>
						<Bars
							rows={taste.drivers.slice(0, 15).map((d) => ({
								feature: d.feature,
								term: d.description || d.feature,
								weight: d.weight,
							}))}
						/>
					</>
				)}
			</details>
		</main>
	);
}
