import {
	ArrowUpRight,
	CopyPlus,
	Ellipsis,
	EyeOff,
	Heart,
	ImageOff,
	Link,
	Undo2,
	X,
} from "lucide-react";
import { DropdownMenu as Menu } from "radix-ui";
import * as React from "react";
import { toast } from "sonner";
import { type Anime, type Explanation, explain, type Filters } from "@/lib/api";
import { Scores, statusLabel } from "./Artwork";
import { Why } from "./Explanation";
import { Synopsis } from "./Synopsis";
import "./detail.css";

export default function Detail({
	model,
	user,
	id,
	anime,
	semantic,
	onClose,
	onSimilar,
	onFeedback,
}: {
	model: string;
	user: string;
	id: number;
	anime?: Anime;
	semantic: Filters["semantic"];
	onClose: () => void;
	onSimilar: () => void;
	onFeedback: (action: "more" | "hide" | "undo") => void;
}) {
	const dialog = React.useRef<HTMLDialogElement>(null);
	const [data, setData] = React.useState<Explanation>();
	const [error, setError] = React.useState("");

	React.useEffect(() => {
		dialog.current?.showModal();
		let stale = false;
		explain(user, id, model, semantic)
			.then((r) => !stale && setData(r))
			.catch((e: Error) => !stale && setError(e.message));
		return () => {
			stale = true;
		};
	}, [user, id, model, semantic]);

	const title = anime?.display_title ?? data?.title ?? "Anime";
	const link = anime?.site_url;
	const aliases = [
		...new Set([
			anime?.title_english,
			anime?.title_romaji,
			anime?.title_native,
			...(anime?.synonyms ?? []),
		]),
	].filter((t) => t && t !== title);
	const [failedBanner, setFailedBanner] = React.useState(false);
	const banner = failedBanner ? null : anime?.banner_image;
	const facts: [string, React.ReactNode][] = anime
		? [
				[
					"Released",
					[anime.season, anime.season_year].filter(Boolean).join(" "),
				],
				["Status", statusLabel(anime.status ?? null)],
				["Other titles", aliases.slice(1).join(", ")],
				["Format", anime.format?.replaceAll("_", " ")],
				["Episodes", anime.episodes],
				["Minutes each", anime.duration],
				["Studios", anime.main_studios?.join(", ")],
				["Source", anime.source?.replaceAll("_", " ")],
				["Genres", anime.genres?.join(", ")],
				["Popularity", anime.popularity?.toLocaleString()],
				["Favourites", anime.favourites?.toLocaleString()],
				[
					"Tags",
					Object.entries(anime.tag_ranks ?? {})
						.sort((a, b) => b[1] - a[1])
						.slice(0, 10)
						.map(([t, r]) => `${t} ${r}%`)
						.join(", "),
				],
			]
		: [];

	return (
		<dialog
			ref={dialog}
			aria-label={title}
			onCancel={(e) => {
				e.preventDefault();
				onClose();
			}}
			className="anime-detail"
		>
			<div className="detail-close">
				<button type="button" aria-label="Close" onClick={onClose}>
					<X size={19} />
				</button>
			</div>
			<div className="detail-banner">
				{(banner || anime?.cover_image) && (
					<img
						className={banner ? "" : "blurred-cover"}
						src={banner || anime?.cover_image || ""}
						alt=""
						onError={(e) => {
							if (banner) setFailedBanner(true);
							else e.currentTarget.hidden = true;
						}}
					/>
				)}
			</div>
			<div className="detail-body">
				<header className="detail-header">
					<div className="detail-cover">
						<ImageOff />
						{anime?.cover_image && (
							<img
								src={anime.cover_image}
								alt={`${title} cover`}
								onError={(e) => {
									e.currentTarget.hidden = true;
								}}
							/>
						)}
					</div>
					<div className="detail-heading">
						<h2>{title}</h2>
						{aliases[0] && <p className="alias">{aliases[0]}</p>}
						{anime && (
							<>
								<p className="detail-meta">
									{[
										anime.format?.replaceAll("_", " "),
										anime.season_year,
										anime.episodes && `${anime.episodes} ep`,
										statusLabel(anime.status),
									]
										.filter(Boolean)
										.join(" · ")}
								</p>
								<Scores anime={anime} />
							</>
						)}
					</div>
				</header>
				<div className="detail-actions">
					<button type="button" className="primary" onClick={onSimilar}>
						<CopyPlus size={17} />
						More like this
					</button>
					{anime && (
						<button
							type="button"
							onClick={() => onFeedback("more")}
							title="Prefer similar titles"
							aria-label="Prefer similar titles"
						>
							<Heart size={17} />
							<span>Prefer similar</span>
						</button>
					)}
					{link && (
						<a
							href={link}
							target="_blank"
							rel="noreferrer"
							aria-label="Open on AniList"
							title="Open on AniList"
						>
							<ArrowUpRight size={18} />
							<span>AniList</span>
						</a>
					)}
					{anime && (
						<Menu.Root>
							<Menu.Trigger aria-label="More actions">
								<Ellipsis size={19} />
							</Menu.Trigger>
							<Menu.Content
								className="menu"
								align="end"
								sideOffset={6}
								collisionPadding={10}
							>
								{link && (
									<Menu.Item
										onSelect={async () => {
											try {
												await navigator.clipboard.writeText(link);
												toast("Link copied");
											} catch {
												toast.error("Couldn’t copy the link");
											}
										}}
									>
										<Link />
										Copy link
									</Menu.Item>
								)}
								<Menu.Item onSelect={() => onFeedback("hide")}>
									<EyeOff />
									Hide anime
								</Menu.Item>
								<Menu.Item onSelect={() => onFeedback("undo")}>
									<Undo2 />
									Remove feedback
								</Menu.Item>
							</Menu.Content>
						</Menu.Root>
					)}
				</div>
				{anime?.genres?.length ? (
					<div className="genre-list">
						{anime.genres.map((g) => (
							<span key={g}>{g}</span>
						))}
					</div>
				) : null}
				{anime?.description && <Synopsis source={anime.description} />}
				{error ? (
					<p role="alert">Couldn’t load the explanation. {error}</p>
				) : data ? (
					<Why data={data} related={anime?.similar_to} />
				) : (
					<p role="status">Loading explanation…</p>
				)}
				{anime && (
					<details className="fold">
						<summary>Anime information &amp; relations</summary>
						<dl className="grid grid-cols-[7rem_1fr] gap-1 text-sm">
							{facts
								.filter(([, v]) => v)
								.map(([k, v]) => (
									<React.Fragment key={k}>
										<dt className="text-[#a1a1b5]">{k}</dt>
										<dd>{v}</dd>
									</React.Fragment>
								))}
						</dl>
						{anime?.relations && anime.relations.length > 0 && (
							<ul className="text-sm">
								{anime.relations.map((r) => (
									<li key={`${r.relation_type}${r.id}`}>
										{r.relation_type.replaceAll("_", " ").toLowerCase()}:{" "}
										{r.title_english ?? r.title_romaji}
									</li>
								))}
							</ul>
						)}
					</details>
				)}
			</div>
		</dialog>
	);
}
