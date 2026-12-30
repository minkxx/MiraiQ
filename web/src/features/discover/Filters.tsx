import {
	Check,
	Clapperboard,
	Layers,
	RotateCcw,
	Settings2,
	SlidersHorizontal,
	Tags,
	X,
} from "lucide-react";
import { motion } from "motion/react";
import { Dialog, Tabs } from "radix-ui";
import { useRef, useState } from "react";
import type { Filters } from "@/lib/api";
import { FilterPicker } from "./FilterPicker";
import "./filters.css";

export const DEFAULTS: Filters = {
	sort: "predicted",
	diversity: 0.25,
	limit: 30,
	include_genres: [],
	exclude_genres: [],
	include_tags: [],
	exclude_tags: [],
	min_tag_rank: 50,
	formats: [],
	year_min: null,
	year_max: null,
	show_sequels: false,
	include_planning: true,
	unreleased: false,
	include_chinese_korean: false,
	semantic: null,
};

const FORMATS = ["TV", "TV_SHORT", "MOVIE", "SPECIAL", "OVA", "ONA", "MUSIC"];
const TOGGLES = [
	["include_planning", "Planned anime"],
	["show_sequels", "Sequels with unwatched prequels"],
	["unreleased", "Unreleased titles"],
	["include_chinese_korean", "Chinese and Korean animation"],
] as const;
const tabs = [
	["genres", "Genres", Layers],
	["tags", "Tags", Tags],
	["anime", "Anime", Clapperboard],
	["ranking", "Ranking", Settings2],
] as const;

function counts(f: Filters) {
	return {
		genres: f.include_genres.length + f.exclude_genres.length,
		tags:
			f.include_tags.length +
			f.exclude_tags.length +
			Number(f.min_tag_rank !== DEFAULTS.min_tag_rank),
		anime:
			f.formats.length +
			Number(f.year_min !== null || f.year_max !== null) +
			TOGGLES.filter(([k]) => f[k] !== DEFAULTS[k]).length,
		ranking:
			Number(f.limit !== DEFAULTS.limit) +
			Number(f.diversity !== DEFAULTS.diversity) +
			Number(!!f.semantic),
	};
}

function Slider({
	label,
	value,
	min = 0,
	max = 100,
	step = 1,
	onChange,
	suffix = "%",
}: {
	label: string;
	value: number;
	min?: number;
	max?: number;
	step?: number;
	suffix?: string;
	onChange: (n: number) => void;
}) {
	return (
		<label className="filter-slider">
			{label}
			<span>
				{value}
				{suffix}
			</span>
			<input
				type="range"
				aria-label={label}
				min={min}
				max={max}
				step={step}
				value={value}
				onChange={(e) => onChange(e.target.valueAsNumber)}
			/>
		</label>
	);
}

export function FilterSheet({
	value,
	onApply,
	planning,
	ranked,
}: {
	value: Filters;
	onApply: (f: Filters) => void;
	planning: boolean;
	ranked: boolean;
}) {
	const [open, setOpen] = useState(false);
	const fromYear = useRef<HTMLInputElement>(null);
	const [tab, setTab] = useState("genres");
	const [draft, setDraft] = useState(value);
	const [revision, resetSearch] = useState(0);
	const set = (patch: Partial<Filters>) =>
		setDraft((d) => ({ ...d, ...patch }));
	const badYears =
		draft.year_min !== null &&
		draft.year_max !== null &&
		draft.year_min > draft.year_max;
	const applied = Object.values(counts(value)).reduce((a, b) => a + b, 0);
	const selected = counts(draft);
	function reset() {
		setDraft({ ...DEFAULTS, sort: value.sort });
		resetSearch((n) => n + 1);
	}

	return (
		<Dialog.Root
			open={open}
			onOpenChange={(next) => {
				if (next) {
					setDraft(value);
					setTab("genres");
				}
				setOpen(next);
			}}
		>
			<Dialog.Trigger aria-label="Filters">
				<SlidersHorizontal />
				Filters{applied > 0 && <span className="filter-total">{applied}</span>}
			</Dialog.Trigger>
			<Dialog.Portal>
				<Dialog.Overlay className="filter-shade" />
				<Dialog.Content className="filter-dialog" aria-describedby={undefined}>
					<header>
						<Dialog.Title>
							<SlidersHorizontal />
							Filters
						</Dialog.Title>
						<Dialog.Close aria-label="Close filters">
							<X />
						</Dialog.Close>
					</header>
					<Tabs.Root value={tab} onValueChange={setTab} className="filter-tabs">
						<Tabs.List aria-label="Filter categories">
							{tabs.map(([key, name, Icon]) => (
								<Tabs.Trigger value={key} key={key}>
									<Icon />
									{name}
									{selected[key] > 0 && (
										<span className="filter-total">{selected[key]}</span>
									)}
									{tab === key && (
										<motion.i
											layoutId="filter-indicator"
											transition={{
												type: "spring",
												bounce: 0.12,
												duration: 0.3,
											}}
										/>
									)}
								</Tabs.Trigger>
							))}
						</Tabs.List>
						{(["genres", "tags"] as const).map((kind) => (
							<Tabs.Content key={kind} value={kind} className="picker-panel">
								<FilterPicker
									key={revision}
									kind={kind}
									include={draft[`include_${kind}`]}
									exclude={draft[`exclude_${kind}`]}
									onChange={(include, exclude) =>
										set({
											[`include_${kind}`]: include,
											[`exclude_${kind}`]: exclude,
										})
									}
								/>
								{kind === "tags" && (
									<Slider
										label="Minimum tag relevance"
										value={draft.min_tag_rank}
										onChange={(min_tag_rank) => set({ min_tag_rank })}
									/>
								)}
							</Tabs.Content>
						))}
						<Tabs.Content value="anime" className="settings-panel">
							<fieldset>
								<legend>Format</legend>
								<div className="choices">
									{FORMATS.map((f) => {
										const active = draft.formats.includes(f);
										return (
											<button
												type="button"
												key={f}
												aria-pressed={active}
												data-state={active ? "included" : "off"}
												onClick={() =>
													set({
														formats: active
															? draft.formats.filter((x) => x !== f)
															: [...draft.formats, f],
													})
												}
											>
												{active && <Check />}
												{f.replace("_", " ")}
											</button>
										);
									})}
								</div>
							</fieldset>
							<fieldset>
								<legend>Release year</legend>
								<div className="year-fields">
									{(["year_min", "year_max"] as const).map((k) => (
										<label key={k}>
											{k === "year_min" ? "From" : "To"}
											<input
												ref={k === "year_min" ? fromYear : undefined}
												aria-label={k === "year_min" ? "From year" : "To year"}
												type="text"
												inputMode="numeric"
												placeholder="Any year"
												maxLength={4}
												value={draft[k] ?? ""}
												aria-invalid={badYears}
												onChange={(e) => {
													if (/^\d*$/.test(e.target.value))
														set({ [k]: Number(e.target.value) || null });
												}}
											/>
										</label>
									))}
								</div>
								{badYears && (
									<p role="alert">
										The start year must be earlier than or equal to the end
										year.
									</p>
								)}
							</fieldset>
							<fieldset>
								<legend>Include in results</legend>
								{TOGGLES.map(([k, text]) => {
									const locked = k === "include_planning" && planning;
									return (
										<label className="filter-switch" key={k}>
											{text}
											{locked && " (required in Planning)"}
											<input
												type="checkbox"
												checked={locked || draft[k]}
												disabled={locked}
												onChange={(e) => set({ [k]: e.target.checked })}
											/>
										</label>
									);
								})}
							</fieldset>
						</Tabs.Content>
						<Tabs.Content value="ranking" className="settings-panel">
							<div>
								{ranked && (
									<Slider
										label="Variety"
										value={Math.round(draft.diversity * 100)}
										step={5}
										onChange={(v) => set({ diversity: v / 100 })}
									/>
								)}
								<p className="hint">
									{ranked
										? "Higher variety spreads picks across more genres and franchises."
										: "Sort by Your score to adjust variety."}
								</p>
							</div>
							<Slider
								label="Number of results"
								value={draft.limit}
								min={1}
								suffix=""
								onChange={(limit) => set({ limit })}
							/>
							<fieldset>
								<legend>Synopsis similarity</legend>
								<div className="choices">
									{([null, "minilm", "bge"] as const).map((id, i) => (
										<button
											key={id ?? "off"}
											type="button"
											aria-pressed={draft.semantic === id}
											data-state={draft.semantic === id ? "included" : "off"}
											onClick={() => set({ semantic: id })}
										>
											{["Off", "MiniLM", "BGE"][i]}
										</button>
									))}
								</div>
								<p className="hint">
									Compare story descriptions using an index built in Settings.
								</p>
							</fieldset>
						</Tabs.Content>
					</Tabs.Root>
					<footer>
						<button type="button" onClick={reset}>
							<RotateCcw />
							Reset
						</button>
						<Dialog.Close>Cancel</Dialog.Close>
						{badYears ? (
							<button
								type="button"
								className="primary"
								onClick={() => {
									setTab("anime");
									requestAnimationFrame(() => fromYear.current?.focus());
								}}
							>
								Check years
							</button>
						) : (
							<button
								type="button"
								className="primary"
								onClick={() => {
									onApply(draft);
									setOpen(false);
								}}
							>
								<Check />
								Apply filters
							</button>
						)}
					</footer>
				</Dialog.Content>
			</Dialog.Portal>
		</Dialog.Root>
	);
}
