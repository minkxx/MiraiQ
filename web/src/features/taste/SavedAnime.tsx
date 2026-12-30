import { Film, Heart, RotateCcw, Search, X } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { toast } from "sonner";
import { type Anime, feedback, read } from "@/lib/api";
import { go } from "@/lib/navigation";

type Saved = Pick<
	Anime,
	"id" | "display_title" | "cover_image" | "format" | "season_year"
> & { action: "more" | "hide" };

export function SavedAnime({ user }: { user: string }) {
	const [items, setItems] = useState<Saved[]>([]);
	const [status, setStatus] = useState("loading");
	const [busy, setBusy] = useState(false);
	const [hidden, setHidden] = useState(false);
	const [query, setQuery] = useState("");
	useEffect(() => {
		if (status !== "loading") return;
		let stale = false;
		read<{ items: Saved[] }>(user, "feedback")
			.then(({ items }) => {
				if (!stale) {
					setItems(items);
					setStatus("ready");
				}
			})
			.catch(() => {
				if (!stale) setStatus("error");
			});
		return () => {
			stale = true;
		};
	}, [user, status]);

	const preferred = items.filter((a) => a.action === "more");
	const list = hidden ? items.filter((a) => a.action === "hide") : preferred;
	const results = list.filter((a) =>
		a.display_title.toLowerCase().includes(query.trim().toLowerCase()),
	);
	async function remove(anime: Saved) {
		setBusy(true);
		try {
			await feedback(user, anime.id, "undo");
			setItems((all) => all.filter((a) => a.id !== anime.id));
			toast.success(hidden ? "Anime unhidden" : "Removed from preferred", {
				description: anime.display_title,
			});
		} catch {
			toast.error("Couldn’t update your preferences. Try again.");
		} finally {
			setBusy(false);
		}
	}
	return (
		<section className="taste-card">
			<h2>
				<Heart />
				Your picks
			</h2>
			<div className="taste-options">
				{["Preferred", "Hidden"].map((label, i) => (
					<button
						type="button"
						key={label}
						aria-pressed={hidden === Boolean(i)}
						onClick={() => {
							setHidden(Boolean(i));
							setQuery("");
						}}
					>
						{label}{" "}
						{status === "ready" && (
							<span>
								{i ? items.length - preferred.length : preferred.length}
							</span>
						)}
					</button>
				))}
			</div>
			{status === "loading" ? (
				<p role="status">Loading your picks…</p>
			) : status === "error" ? (
				<p role="alert">
					Couldn’t load your picks.{" "}
					<button
						type="button"
						className="underline"
						onClick={() => setStatus("loading")}
					>
						Retry
					</button>
				</p>
			) : (
				<>
					<p>
						{hidden
							? "These titles are excluded from recommendations."
							: "These titles help MiraiQ recommend similar anime."}
					</p>
					{(list.length > 5 || query) && (
						<label className="mt-3 flex items-center gap-2 rounded-lg bg-white/5 px-3">
							<Search size={16} />
							<input
								type="search"
								className="min-w-0 flex-1 py-2"
								placeholder="Search titles"
								aria-label="Search titles"
								value={query}
								onChange={(e) => setQuery(e.target.value)}
							/>
						</label>
					)}
					{!list.length ? (
						<div className="my-8 text-center">
							<p>
								{hidden
									? "No hidden titles."
									: "Choose “Prefer similar” on an anime to add it here."}
							</p>
							<button
								className="taste-link"
								type="button"
								onClick={() => go(user)}
							>
								Browse recommendations →
							</button>
						</div>
					) : !results.length ? (
						<p role="status">No matching titles.</p>
					) : (
						<ul className="mt-3 max-h-96 overflow-y-auto [scrollbar-width:thin]">
							{results.map((a) => {
								const action = hidden ? "Unhide" : "Remove from preferred";
								return (
									<motion.li
										key={a.id}
										initial={{ opacity: 0, y: 4 }}
										animate={{ opacity: 1, y: 0 }}
										className="flex items-center gap-3 border-t border-white/5 py-2"
									>
										<span className="relative grid h-16 w-12 shrink-0 place-items-center overflow-hidden rounded-md bg-white/5 text-white/40">
											<Film size={18} />
											{a.cover_image && (
												<img
													className="absolute inset-0 size-full object-cover"
													loading="lazy"
													src={a.cover_image}
													alt=""
													onError={(e) => {
														e.currentTarget.hidden = true;
													}}
												/>
											)}
										</span>
										<div className="min-w-0 flex-1">
											<strong className="block text-sm font-medium wrap-anywhere">
												{a.display_title}
											</strong>
											<small className="text-(--dim)">
												{[a.format?.replaceAll("_", " "), a.season_year]
													.filter(Boolean)
													.join(" · ")}
											</small>
											{!hidden && (
												<button
													type="button"
													className="taste-link"
													onClick={() => go(user, "similar", a.id)}
												>
													Find similar →
												</button>
											)}
										</div>
										<button
											type="button"
											className="taste-remove"
											disabled={busy}
											title={action}
											aria-label={`${action}: ${a.display_title}`}
											onClick={() => remove(a)}
										>
											{hidden ? <RotateCcw size={17} /> : <X size={18} />}
										</button>
									</motion.li>
								);
							})}
						</ul>
					)}
				</>
			)}
		</section>
	);
}
