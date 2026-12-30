import { ImageOff, Star } from "lucide-react";
import * as React from "react";
import type { Explanation } from "@/lib/api";

const signed = (n: number) => `${n > 0 ? "+" : ""}${n.toFixed(2)}`;
function Range({ data }: { data: Explanation }) {
	const marks = [
		["Your estimated rating", data.estimate, "bg-violet-400"],
		["Community rating", data.community, "bg-fuchsia-300"],
	] as const;
	return (
		<div className="space-y-2 text-sm">
			<div aria-hidden="true" className="relative h-3 rounded-full bg-white/10">
				{data.interval && (
					<span
						className="absolute h-full rounded-full bg-violet-400/40"
						style={{
							left: `${data.interval.low * 10}%`,
							width: `${(data.interval.high - data.interval.low) * 10}%`,
						}}
					/>
				)}
				{marks.map(
					([name, value, color]) =>
						value !== null && (
							<span
								key={name}
								className={`absolute -top-1 h-5 w-1 ${color}`}
								style={{ left: `${Math.min(10, Math.max(0, value)) * 10}%` }}
							/>
						),
				)}
			</div>
			<dl className="grid grid-cols-2 gap-1 tabular-nums">
				<dt>Ranking score</dt>
				<dd>{data.score.toFixed(1)}</dd>
				{marks.map(([name, value]) => (
					<React.Fragment key={name}>
						<dt>{name}</dt>
						<dd>{value?.toFixed(1) ?? "Not available"}</dd>
					</React.Fragment>
				))}
				{data.interval && (
					<>
						<dt>Rating range</dt>
						<dd>
							{data.interval.low.toFixed(1)} to {data.interval.high.toFixed(1)}
						</dd>
					</>
				)}
			</dl>
			<p className="text-[#a1a1b5]">
				{data.interval
					? `In ${data.interval.count} past test predictions like this, ${Math.round(data.interval.within_one * 100)}% were within 1 point of the real rating. This is not the chance you’ll enjoy it.`
					: "No rating range is available, because this model has no calibration data for this score."}
			</p>
		</div>
	);
}

export function Why({
	data,
	related,
}: {
	data: Explanation;
	related?: Explanation["matches"];
}) {
	return (
		<>
			{data.matches.length > 0 && (
				<section className="matches">
					<h3>Closest titles you’ve watched</h3>
					<ul>
						{data.matches.map((m) => {
							const fallback = related?.find(
								(item) => item.watched_media_id === m.watched_media_id,
							)?.watched_cover_image;
							const cover = m.watched_cover_image || fallback;
							const shared = [
								...new Set([
									...m.shared_genres,
									...m.shared_tags,
									...m.shared_studios,
								]),
							];
							return (
								<li key={m.watched_media_id}>
									<div className="match-cover">
										<ImageOff size={18} />
										{cover && (
											<img
												key={cover}
												width={74}
												height={111}
												referrerPolicy="no-referrer"
												src={cover}
												alt={`${m.watched_title} cover`}
												onError={(e) => {
													const img = e.currentTarget;
													if (fallback && img.getAttribute("src") !== fallback)
														img.src = fallback;
													else img.hidden = true;
												}}
											/>
										)}
									</div>
									<div>
										<h4>{m.watched_title}</h4>
										<div className="match-stats">
											{m.watched_score != null && (
												<span>
													<Star size={13} fill="currentColor" />
													You rated {m.watched_score.toFixed(1)}
												</span>
											)}
											{m.similarity != null && (
												<span>{Math.round(m.similarity * 100)}% similar</span>
											)}
										</div>
										{shared.length > 0 && (
											<p>Shared · {shared.slice(0, 6).join(", ")}</p>
										)}
										{m.synopsis_similarity != null && (
											<p>
												Synopsis similarity{" "}
												{Math.round(m.synopsis_similarity * 100)}%
											</p>
										)}
									</div>
								</li>
							);
						})}
					</ul>
				</section>
			)}
			<details className="fold">
				<summary>Why MiraiQ recommends this</summary>
				<Range data={data} />
				{data.preferences.length > 0 && (
					<p className="text-sm">
						Taste associations:{" "}
						{data.preferences
							.map(
								([term, v]) => `${term} (${v > 0 ? "in favour" : "against"})`,
							)
							.join(", ")}
					</p>
				)}
				<details className="text-sm">
					<summary>How the score was built</summary>
					<ul>
						{data.features.map(([label, value, kind]) => (
							<li key={label}>
								{label}: {kind === "base" ? value.toFixed(2) : signed(value)}
							</li>
						))}
					</ul>
					{data.components.length > 0 && (
						<ul className="mt-2">
							{data.components.map(([name, weight, score]) => (
								<li key={name}>
									{name}: predicts {score.toFixed(1)}, weight{" "}
									{Math.round(weight * 100)}%
								</li>
							))}
						</ul>
					)}
				</details>
			</details>
		</>
	);
}
