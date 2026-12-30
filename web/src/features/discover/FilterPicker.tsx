import { Check, Minus, Plus, Search, X } from "lucide-react";
import { useEffect, useState } from "react";
import { labels } from "@/lib/api";

type PickerProps = {
	kind: "genres" | "tags";
	include: string[];
	exclude: string[];
	onChange: (include: string[], exclude: string[]) => void;
};

export function FilterPicker({
	kind,
	include,
	exclude,
	onChange,
}: PickerProps) {
	const [search, setSearch] = useState("");
	const [negative, setNegative] = useState(false);
	const [options, setOptions] = useState<string[]>();
	const [error, setError] = useState("");
	const [attempt, retry] = useState(0);

	useEffect(() => {
		let current = true;
		setError("");
		labels(kind === "genres", attempt > 0)
			.then((values) => {
				if (current) setOptions(values);
			})
			.catch((e) => {
				if (current) setError(e.message);
			});
		return () => {
			current = false;
		};
	}, [kind, attempt]);

	function toggle(label: string) {
		const positives = include.filter((v) => v !== label);
		const negatives = exclude.filter((v) => v !== label);
		if (negative) {
			if (!exclude.includes(label)) negatives.push(label);
		} else if (!include.includes(label)) positives.push(label);
		onChange(positives, negatives);
	}
	const term = search.trim().toLowerCase();
	const visible = options?.filter((v) => v.toLowerCase().includes(term));
	const selected = [...include, ...exclude];
	return (
		<>
			<div className="picker-tools">
				<label className="filter-search">
					<Search />
					<input
						type="search"
						placeholder={`Search ${kind}`}
						aria-label={`Search ${kind}`}
						value={search}
						onChange={(e) => setSearch(e.target.value)}
					/>
				</label>
				<div className="polarity">
					<button
						type="button"
						aria-pressed={!negative}
						onClick={() => setNegative(false)}
					>
						<Plus />
						Include
					</button>
					<button
						type="button"
						aria-pressed={negative}
						onClick={() => setNegative(true)}
					>
						<Minus />
						Exclude
					</button>
				</div>
			</div>
			<p className="hint">
				{negative
					? `Hide titles that match any excluded ${kind}.`
					: kind === "genres"
						? "Titles must match all included genres."
						: "Titles must match at least one included tag."}
			</p>
			{selected.length > 0 && (
				<div className="picked">
					{selected.map((v) => (
						<button
							key={v}
							type="button"
							data-state={exclude.includes(v) ? "excluded" : "included"}
							aria-label={`Remove ${v}`}
							onClick={() =>
								onChange(
									include.filter((x) => x !== v),
									exclude.filter((x) => x !== v),
								)
							}
						>
							{exclude.includes(v) ? <Minus /> : <Plus />}
							{v}
							<X />
						</button>
					))}
				</div>
			)}
			<div className="option-scroll">
				{error ? (
					<p role="alert">
						Couldn’t load {kind}. {error}{" "}
						<button type="button" onClick={() => retry((n) => n + 1)}>
							Retry
						</button>
					</p>
				) : !visible ? (
					<p role="status">Loading {kind}…</p>
				) : !visible.length ? (
					<p role="status">
						{term
							? `No ${kind} match “${search}”.`
							: `No ${kind} available in the catalog.`}
					</p>
				) : (
					<div className="choices">
						{visible.map((v) => {
							const state = include.includes(v)
								? "included"
								: exclude.includes(v)
									? "excluded"
									: "off";
							return (
								<button
									key={v}
									type="button"
									aria-pressed={
										negative ? state === "excluded" : state === "included"
									}
									data-state={state}
									onClick={() => toggle(v)}
								>
									{state === "included" ? (
										<Check />
									) : state === "excluded" ? (
										<Minus />
									) : null}
									{v}
								</button>
							);
						})}
					</div>
				)}
			</div>
		</>
	);
}
