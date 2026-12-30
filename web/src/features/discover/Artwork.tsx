import {
	ArrowUpRight,
	Bookmark,
	CalendarDays,
	ChevronLeft,
	ChevronRight,
	CopyPlus,
	Ellipsis,
	EyeOff,
	Heart,
	ImageOff,
	Info,
	Sparkles,
	Star,
	Tv,
	UsersRound,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { DropdownMenu as Menu } from "radix-ui";
import { useState } from "react";
import type { Anime } from "@/lib/api";
import { show } from "@/lib/navigation";

type Gallery = {
	items: Anime[];
	titleOf: (anime: Anime) => string;
	similar: (id: number) => void;
};

export function statusLabel(status: string | null) {
	switch (status) {
		case "FINISHED":
			return "Finished";
		case "RELEASING":
			return "Airing";
		case "NOT_YET_RELEASED":
			return "Upcoming";
		case "CANCELLED":
			return "Cancelled";
		case "HIATUS":
			return "Hiatus";
		default:
			return status?.replaceAll("_", " ");
	}
}

export function Scores({
	anime,
	list = false,
}: {
	anime: Anime;
	list?: boolean;
}) {
	const community = anime.community_score ?? anime.community_score_pred;
	return (
		<span className="scores">
			<span title="Your predicted score out of 10">
				<Star size={13} fill="currentColor" />
				<span>{list ? "Predicted" : "You"}</span>{" "}
				{anime.predicted_score.toFixed(1)}
			</span>
			<span title="Community score out of 10">
				<UsersRound size={14} />
				<span>Community</span> {community?.toFixed(1) ?? "—"}
			</span>
		</span>
	);
}

export function Hero({ items, titleOf, similar }: Gallery) {
	const [slide, setSlide] = useState(0);
	const current = slide % items.length;
	const a = items[current];
	const src = a.banner_image || a.cover_image;
	return (
		<section className="hero" aria-label="Featured anime">
			<AnimatePresence initial={false}>
				{src && (
					<motion.img
						key={src}
						src={src}
						alt=""
						onError={(e) => {
							e.currentTarget.hidden = true;
						}}
						initial={{ opacity: 0, scale: 1.04 }}
						animate={{ opacity: 1, scale: 1 }}
						exit={{ opacity: 0 }}
						transition={{ duration: 0.4 }}
					/>
				)}
			</AnimatePresence>
			<motion.div
				className="caption"
				key={a.id}
				initial={{ opacity: 0, y: 8 }}
				animate={{ opacity: 1, y: 0 }}
			>
				<div className="eyebrow">
					<Sparkles size={16} />
					Featured pick
				</div>
				<h1>{titleOf(a)}</h1>
				<div className="metadata">
					<Scores anime={a} />
					{[a.season_year, a.format, ...(a.genres?.slice(0, 2) ?? [])]
						.filter(Boolean)
						.map((v) => (
							<span key={v}>{v}</span>
						))}
				</div>
				<p>
					{a.description
						?.replace(/~![\s\S]*?!~/g, "…")
						.replace(/<[^>]*>/g, " ")
						.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
						.replace(/\*\*|__|~~/g, "")
						.replaceAll("&amp;", "&")}
				</p>
				<div className="hero-actions">
					<button type="button" className="primary" onClick={() => show(a.id)}>
						<Info />
						Why this anime?
					</button>
					<button type="button" onClick={() => similar(a.id)}>
						<CopyPlus />
						More like this
					</button>
					{a.site_url && (
						<a
							aria-label="Open on AniList"
							title="Open on AniList"
							href={a.site_url}
							target="_blank"
							rel="noreferrer"
						>
							<ArrowUpRight />
						</a>
					)}
				</div>
			</motion.div>
			{items.length > 1 && (
				<div className="slides">
					<button
						type="button"
						aria-label="Previous anime"
						onClick={() =>
							setSlide((current + items.length - 1) % items.length)
						}
					>
						<ChevronLeft />
					</button>
					{items.map((item, i) => (
						<button
							type="button"
							key={item.id}
							aria-label={`Feature ${titleOf(item)}`}
							aria-pressed={current === i}
							onClick={() => setSlide(i)}
						>
							<motion.span animate={{ width: i === current ? 22 : 6 }} />
						</button>
					))}
					<button
						type="button"
						aria-label="Next anime"
						onClick={() => setSlide((current + 1) % items.length)}
					>
						<ChevronRight />
					</button>
				</div>
			)}
		</section>
	);
}

function CardMetadata({
	anime,
	list = false,
}: {
	anime: Anime;
	list?: boolean;
}) {
	return (
		<span className={list ? "list-info" : "cover-info"}>
			<Scores anime={anime} list={list} />
			{(list || anime.format) && (
				<span className="cover-meta">
					<Tv />
					{list && <span>Format</span>}
					{anime.format?.replaceAll("_", " ") || "—"}
				</span>
			)}
			{(list || anime.season_year) && (
				<span className="cover-meta">
					<CalendarDays />
					{list && <span>Year</span>}
					{anime.season_year ?? "—"}
				</span>
			)}
		</span>
	);
}
type Cards = Gallery & {
	list: boolean;
	dense: boolean;
	act: (anime: Anime, action: "more" | "hide") => void;
};

export function Posters({ items, titleOf, similar, list, dense, act }: Cards) {
	return (
		<ul className={list ? "results rows" : dense ? "results dense" : "results"}>
			<AnimatePresence mode="popLayout">
				{items.map((a, i) => (
					<motion.li
						key={a.id}
						layout="position"
						initial={{ opacity: 0, y: 12 }}
						animate={{ opacity: 1, y: 0 }}
						exit={{ opacity: 0, scale: 0.94 }}
						transition={{ duration: 0.24, delay: Math.min(i, 6) * 0.025 }}
					>
						<button className="poster" type="button" onClick={() => show(a.id)}>
							<span className="cover">
								<ImageOff />
								{a.cover_image && (
									<img
										loading="lazy"
										src={a.cover_image}
										alt=""
										onError={(e) => {
											e.currentTarget.hidden = true;
										}}
									/>
								)}
								{a.is_planning && (
									<span className="planned">
										<Bookmark size={12} fill="currentColor" />
										Planned
									</span>
								)}
								{!list && <CardMetadata anime={a} />}
							</span>
							<span className="poster-copy">
								<b>{titleOf(a)}</b>
								{list && <CardMetadata anime={a} list />}
							</span>
						</button>
						<Menu.Root>
							<Menu.Trigger
								className="more"
								aria-label={`Actions for ${titleOf(a)}`}
							>
								<Ellipsis size={18} />
							</Menu.Trigger>
							<Menu.Portal>
								<Menu.Content
									className="menu"
									sideOffset={5}
									align="end"
									collisionPadding={10}
								>
									<Menu.Item onSelect={() => similar(a.id)}>
										<CopyPlus />
										More like this
									</Menu.Item>
									<Menu.Item onSelect={() => act(a, "more")}>
										<Heart />
										Prefer similar titles
									</Menu.Item>
									<Menu.Item onSelect={() => act(a, "hide")}>
										<EyeOff />
										Hide anime
									</Menu.Item>
								</Menu.Content>
							</Menu.Portal>
						</Menu.Root>
					</motion.li>
				))}
			</AnimatePresence>
		</ul>
	);
}
