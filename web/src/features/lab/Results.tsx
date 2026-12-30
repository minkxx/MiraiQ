import type { Evaluation, Training } from "@/lib/api";
import { name } from "@/lib/models";

function direction(metric: string) {
	if (/rmse|mae|width/i.test(metric)) return "lower is better";
	if (/ndcg|precision|recall|spearman|hit/i.test(metric))
		return "higher is better";
	return "";
}

export function Results({ data }: { data: Evaluation }) {
	const rows = Object.entries(data.snapshot.results);
	const { counts, selections } = data.snapshot;
	const metrics = [
		...new Set(
			rows.flatMap(([, r]) =>
				Object.keys(r).filter((k) => typeof r[k] === "number"),
			),
		),
	];
	return (
		<div className="space-y-4">
			<h2>Best tested model · {name(data.best_model)}</h2>
			<p>
				{data.split} split · {baselineDelta(data)}
			</p>
			{counts && (
				<p>
					{counts.ratings} ratings · {counts.candidates} candidates ·{" "}
					{counts.missing} unmatched · {counts.undated} excluded for missing
					dates
				</p>
			)}
			{Boolean(selections?.length) && (
				<p>
					Auto choices by split ·{" "}
					{selections?.map((s) => name(s.winner)).join(", ")}
				</p>
			)}
			<p>
				RMSE penalizes large misses more. MAE is the average absolute miss in
				rating points. Lower is better for both.
			</p>
			{rows
				.filter(([, r]) => typeof r.rmse === "number")
				.sort((a, b) => Number(a[1].rmse) - Number(b[1].rmse))
				.map(([id, row]) => (
					<div key={id} className="lab-score">
						<span>{name(id)}</span>
						<strong>{Number(row.rmse).toFixed(3)} RMSE</strong>
						<small>
							{typeof row.mae === "number" ? row.mae.toFixed(3) : "—"} MAE
						</small>
					</div>
				))}
			<details>
				<summary>All metrics and ranking quality</summary>
				<p>
					Recall@10 measures how many eligible highly rated titles appear in the
					first ten picks. NDCG@10 rewards putting them nearer the top.
				</p>
				<div className="overflow-x-auto">
					<table className="w-full text-left text-sm tabular-nums">
						<thead>
							<tr>
								<th className="pr-4">Model</th>
								{metrics.map((m) => (
									<th key={m} className="pr-4">
										{m}
										<span className="block text-xs font-normal text-[#a1a1b5]">
											{direction(m)}
										</span>
									</th>
								))}
							</tr>
						</thead>
						<tbody>
							{rows.map(([model, r]) => (
								<tr
									key={model}
									className={
										model === data.best_model ? "text-emerald-300" : ""
									}
								>
									<th className="pr-4 font-normal">{name(model)}</th>
									{metrics.map((m) => (
										<td key={m} className="pr-4">
											{typeof r[m] === "number"
												? (r[m] as number).toFixed(3)
												: ""}
										</td>
									))}
								</tr>
							))}
						</tbody>
					</table>
				</div>
			</details>
			{data.comparison && (
				<pre className="overflow-x-auto rounded-md bg-white/5 p-3 text-xs">
					{data.comparison}
				</pre>
			)}
		</div>
	);
}

export function TrainingResult({
	data,
	onUse,
}: {
	data: Training;
	onUse: (id: string) => void;
}) {
	const selection = data.selection;
	return (
		<section>
			<h2>Training complete · {name(data.model)}</h2>
			{selection && (
				<p>
					Auto chose {name(selection.winner)}.{" "}
					{data.n_rated < 10 &&
						"Auto uses Ridge until 10 matched ratings are available."}
				</p>
			)}
			<div className="lab-metrics">
				{[
					["Rated", data.n_rated],
					["Samples", data.n_samples],
					["Features", data.n_features],
					["Validation RMSE", data.cv_rmse?.toFixed(3) ?? "—"],
				].map(([label, value]) => (
					<div key={label}>
						<small>{label}</small>
						<strong>{value}</strong>
					</div>
				))}
			</div>
			<p>
				{data.cv_rmse == null
					? "Validation needs at least 10 matched ratings."
					: "Lower RMSE means smaller prediction errors on held-out ratings. Large misses count more heavily."}
			</p>
			<button
				type="button"
				className="primary"
				onClick={() => onUse(data.model)}
			>
				Use for recommendations
			</button>
			{selection && Object.keys(selection.rmse).length > 0 && (
				<details>
					<summary>Auto selection scores</summary>
					{Object.entries(selection.rmse)
						.sort((a, b) => a[1] - b[1])
						.map(([id, error]) => (
							<p key={id}>
								{name(id)} · {error.toFixed(3)} RMSE{" "}
								{selection.weights &&
									` · ${Math.round((selection.weights[id] ?? 0) * 100)}% of blend`}
							</p>
						))}
				</details>
			)}
			{data.taste_drivers.length > 0 && (
				<details>
					<summary>Strongest influences</summary>
					{data.taste_drivers.map((d) => (
						<p key={d.feature}>
							{d.description || d.feature} ·{" "}
							{d.is_positive ? "Raises" : "Lowers"} scores
						</p>
					))}
				</details>
			)}
		</section>
	);
}

function baselineDelta(data: Evaluation) {
	const error = data.snapshot.results[data.best_model]?.rmse;
	if (typeof error !== "number" || !(data.baseline_rmse > 0))
		return "Compared by RMSE";
	const change = 100 * (error / data.baseline_rmse - 1);
	return Math.abs(change) < 0.05
		? "Matches the mean-rating baseline"
		: `${Math.abs(change).toFixed(1)}% ${change < 0 ? "lower" : "higher"} RMSE than always predicting your average rating`;
}
