import { cloneElement, type ReactElement, useId, useState } from "react";
import type { Info } from "@/lib/api";
import { NAMES, name } from "@/lib/models";

const guide: Record<string, string> = {
	auto: "Tests installed models and a possible blend. Slower, but chooses by validation error. With fewer than 10 matched ratings it uses Ridge.",
	ridge:
		"Fast linear model. Shrinks extreme weights, which helps with sparse ratings but misses complex combinations.",
	elastic_net:
		"Linear model that can drop weak signals. Useful with many tags, though rare preferences may disappear.",
	gbr: "Builds trees in sequence to correct errors. Captures combinations of traits at a higher cost than Ridge.",
	hist_gbr:
		"Groups values into bins to speed up boosting on larger lists. Fine differences can be lost.",
	random_forest:
		"Averages many trees to smooth predictions. Costs more memory and may soften unusually high scores.",
	extra_trees:
		"Adds randomness to tree splits. Can capture interactions but may smooth out subtle preferences.",
	catboost:
		"Boosted trees that learn combinations of signals. More training work than a linear model.",
	lightgbm:
		"Fast tree boosting for larger datasets. Can fit noise on small lists.",
	xgboost:
		"Regularized boosted trees. Learns nonlinear patterns with more computation than Ridge.",
};
function Field({
	label,
	hint,
	children,
}: {
	label: string;
	hint: string;
	children: ReactElement<{ id: string; "aria-describedby": string }>;
}) {
	const id = useId();
	return (
		<div className="lab-field">
			<label htmlFor={id}>{label}</label>
			{cloneElement(children, { id, "aria-describedby": `${id}-hint` })}
			<small id={`${id}-hint`}>{hint}</small>
		</div>
	);
}
function NumberField({
	id,
	label,
	hint,
	value,
	min,
	max,
	step = 1,
	onValue,
}: {
	id: string;
	label: string;
	hint: string;
	value: number;
	min: number;
	max?: number;
	step?: number;
	onValue?: (n: number) => void;
}) {
	return (
		<Field label={label} hint={hint}>
			<input
				name={id}
				type="number"
				min={min}
				max={max}
				defaultValue={value}
				required
				step={step}
				onChange={(e) => onValue?.(e.target.valueAsNumber)}
			/>
		</Field>
	);
}
function Toggle({
	id,
	label,
	hint,
	on = false,
}: {
	id: string;
	label: string;
	hint: string;
	on?: boolean;
}) {
	return (
		<label className="lab-toggle">
			<input type="checkbox" name={id} defaultChecked={on} />
			<span>
				{label}
				<small>{hint}</small>
			</span>
		</label>
	);
}
function Personalize() {
	return (
		<Toggle
			id="personalized"
			label="Personalization"
			on
			hint="Learns your rating scale and preferences for genres, tags and studios. Turn off to test a simpler model trained on your scores."
		/>
	);
}
export function TrainFields({ model, info }: { model: string; info?: Info }) {
	const [choice, setChosen] = useState(model);
	const chosen =
		info?.installed_models && !info.installed_models.includes(choice)
			? "auto"
			: choice;
	return (
		<>
			<div className="lab-grid">
				<Field label="Training model" hint={guide[chosen]}>
					<select
						name="model"
						value={chosen}
						onChange={(e) => setChosen(e.target.value)}
					>
						<option value="auto">Auto · Recommended</option>
						{(info?.installed_models ?? Object.keys(NAMES)).map((id) => (
							<option key={id} value={id}>
								{name(id)}
							</option>
						))}
					</select>
				</Field>
				<NumberField
					id="min_ratings"
					label="Minimum ratings"
					value={5}
					min={1}
					hint={`Training requires this many matched ratings. Raising the minimum only sets a cutoff. All matched ratings still count.${info ? ` You have ${info.matched}.` : ""}`}
				/>
			</div>
			<h2>What the model learns from</h2>
			<div className="lab-grid">
				<Personalize />
				<Toggle
					label="Anime metadata"
					id="include_metadata"
					on
					hint="Adds year, length, popularity and community score. Helps distinguish similar titles but may favor popular picks."
				/>
				<Toggle
					label="Format"
					id="include_format"
					hint="Adds TV, movie, OVA and ONA indicators. Useful if your scores vary by format."
				/>
				<Toggle
					label="Source material"
					id="include_source"
					hint="Distinguishes adaptations and originals. Has little effect if most of your list shares a source."
				/>
			</div>
			<details>
				<summary>Advanced feature thresholds</summary>
				<div className="lab-grid">
					<NumberField
						id="tag_threshold"
						label="Minimum tag relevance · 0–100"
						value={50}
						min={0}
						max={100}
						hint="Higher values favor defining tags. Lower values let more subtle themes in and may add noise."
					/>
					<NumberField
						id="min_studio_count"
						label="Minimum titles per studio"
						value={3}
						min={1}
						hint="A main studio needs this many appearances to get its own feature. Raising this reduces the influence of rare studios."
					/>
				</div>
			</details>
			<small>
				{info?.available_models.includes(chosen)
					? `Training replaces your saved ${name(chosen)} model.`
					: "Training saves this model to your profile."}{" "}
				You can choose which model to use after training.
			</small>
		</>
	);
}
const splits: Record<string, string> = {
	random:
		"Shuffles ratings across folds. Good for a general check, but related seasons can appear on both sides.",
	franchise:
		"Keeps related titles together to test unfamiliar series. Fewer independent groups may make scores less stable.",
	temporal:
		"Trains on earlier ratings and tests later ones. Only dated completions count. Requires at least three ratings across two dates.",
};
export function EvaluateFields({ info }: { info?: Info }) {
	const [split, setSplit] = useState("random");
	const [selected, setSelected] = useState<string[]>([]);
	const models = info?.installed_models ?? Object.keys(NAMES);
	const [folds, setFolds] = useState(5);
	const [portion, setPortion] = useState(0.2);
	const runs = (selected.length || models.length) * folds;
	return (
		<>
			<fieldset>
				<legend>Models to compare</legend>
				<small>
					{selected.length
						? `${selected.length} selected`
						: `All ${models.length} installed models`}
					. Choose fewer for a faster test. Evaluation trains fresh models with
					default feature thresholds and leaves saved models unchanged.
				</small>
				<div className="lab-models">
					{models.map((id) => (
						<label key={id}>
							<input
								type="checkbox"
								name="models"
								value={id}
								checked={selected.includes(id)}
								onChange={(e) =>
									setSelected(
										e.target.checked
											? [...selected, id]
											: selected.filter((m) => m !== id),
									)
								}
							/>
							{name(id)}
						</label>
					))}
				</div>
			</fieldset>
			<div className="lab-grid">
				<Toggle
					id="auto"
					label="Also test Auto"
					hint="Repeats automatic selection inside each training split using all installed candidates. This can add substantial runtime."
				/>
				<Personalize />
			</div>
			<h2>How to test</h2>
			<div className="lab-grid">
				<Field label="Test split" hint={splits[split]}>
					<select
						name="split"
						value={split}
						onChange={(e) => setSplit(e.target.value)}
					>
						<option value="random">Random</option>
						<option value="franchise">By franchise</option>
						<option value="temporal">By completion date</option>
					</select>
				</Field>
				{split === "temporal" ? (
					<NumberField
						key="test"
						label="Test proportion"
						id="test_size"
						min={0.01}
						max={0.99}
						step={0.01}
						value={Number.isFinite(portion) ? portion : 0.2}
						onValue={setPortion}
						hint={`${portion > 0 && portion < 1 ? `Test on the latest ~${Math.round(portion * 100)}% of dated ratings.` : "Enter a value from 0.01 to 0.99."} A larger test leaves fewer examples to learn from. Same-day ratings stay together.`}
					/>
				) : (
					<>
						<NumberField
							label="Folds"
							id="n_splits"
							value={Number.isFinite(folds) ? folds : 5}
							min={2}
							onValue={setFolds}
							hint={`${Number.isInteger(folds) && folds >= 2 ? `Up to ${runs.toLocaleString()} model fits before Auto.` : "Enter at least two folds."} More folds leave more data per fit and take longer.`}
						/>
						<NumberField
							label="Random seed"
							id="seed"
							min={0}
							max={4294967295}
							value={42}
							hint="Keep this fixed to repeat the same split on the same data. Change it to check how stable the result is."
						/>
					</>
				)}
				<NumberField
					label="Ranking diversity · 0–1"
					id="diversity"
					min={0}
					max={1}
					step={0.01}
					value={0}
					hint="0 ranks by predicted score. Higher values spread picks across different titles and can change top results without changing rating error."
				/>
				<Field
					label="Synopsis encoder"
					hint="Uses story similarity for ranking. Requires a complete matching index built in Settings. Leave off for a faster baseline."
				>
					<select name="semantic">
						<option value="">Off</option>
						<option value="minilm">MiniLM</option>
						<option value="bge">BGE</option>
					</select>
				</Field>
			</div>
			<h2>
				Benchmarks <small>Optional</small>
			</h2>
			<div className="lab-grid">
				<Field
					label="Save this run as"
					hint="Stores results for later comparison. Use a new name with letters, numbers, underscores or hyphens."
				>
					<input
						name="save"
						pattern="[\p{L}\p{N}_\-]+"
						placeholder="e.g. winter-01"
					/>
				</Field>
				<Field
					label="Compare against"
					hint="Shows changes from a saved run. Requires matching data and test splits. Keep the seed fixed."
				>
					{info?.benchmarks ? (
						<select name="compare">
							<option value="">
								{info.benchmarks.length ? "No comparison" : "No saved runs"}
							</option>
							{info.benchmarks.map((b) => (
								<option key={b}>{b}</option>
							))}
						</select>
					) : (
						<input name="compare" placeholder="Saved name" />
					)}
				</Field>
			</div>
		</>
	);
}
