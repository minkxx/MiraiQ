import {
	Brain,
	ChartNoAxesCombined,
	LoaderCircle,
	Play,
	RotateCcw,
} from "lucide-react";
import * as React from "react";
import {
	type Evaluation,
	evaluate,
	type Info,
	read,
	type Training,
	train,
} from "@/lib/api";
import { name } from "@/lib/models";
import { EvaluateFields, TrainFields } from "./Fields";
import { Results, TrainingResult } from "./Results";
import "./lab.css";

export function LabPage({
	user,
	model,
	onUse,
}: {
	user: string;
	model: string;
	onUse: (id: string) => void;
}) {
	const [info, setInfo] = React.useState<Info>();
	const [trained, setTrained] = React.useState<Training>();
	const [evaluateTab, setEvaluateTab] = React.useState(false);
	const [report, setReport] = React.useState<Evaluation>();
	const [busy, setBusy] = React.useState("");
	const [error, setError] = React.useState("");

	const [revision, reset] = React.useState([0, 0]);
	const resultRef = React.useRef<HTMLDivElement>(null);
	const load = React.useCallback(() => {
		read<Info>(user, "info")
			.then(setInfo)
			.catch((e: Error) => setError(e.message));
	}, [user]);
	React.useEffect(load, [load]);

	async function run(label: string, task: () => Promise<void>) {
		if (evaluateTab) setReport(undefined);
		else setTrained(undefined);
		setBusy(label);
		setError("");
		try {
			await task();
			requestAnimationFrame(() => resultRef.current?.focus());
		} catch (e) {
			setError((e as Error).message);
		}
		setBusy("");
	}

	function onTrain(e: React.FormEvent<HTMLFormElement>) {
		e.preventDefault();
		const f = new FormData(e.currentTarget);
		run("Training", async () => {
			setTrained(
				await train(user, {
					model: f.get("model"),
					min_ratings: Number(f.get("min_ratings")),
					tag_threshold: Number(f.get("tag_threshold")),
					min_studio_count: Number(f.get("min_studio_count")),
					include_format: f.has("include_format"),
					include_source: f.has("include_source"),
					include_metadata: f.has("include_metadata"),
					personalized: f.has("personalized"),
				}),
			);
			load();
		});
	}

	function onEvaluate(e: React.FormEvent<HTMLFormElement>) {
		e.preventDefault();
		const f = new FormData(e.currentTarget);
		const models = f.getAll("models");
		run("Evaluating", async () => {
			setReport(
				await evaluate(user, {
					models: models.length ? models : null,
					auto: f.has("auto"),
					personalized: f.has("personalized"),
					temporal: f.get("split") === "temporal",
					franchise: f.get("split") === "franchise",
					...(f.has("test_size")
						? { test_size: Number(f.get("test_size")) }
						: {
								n_splits: Number(f.get("n_splits")),
								seed: Number(f.get("seed")),
							}),
					diversity: Number(f.get("diversity")),
					semantic: f.get("semantic") || null,
					save: f.get("save") || null,
					compare: f.get("compare") || null,
				}),
			);
			if (f.get("save")) load();
		});
	}
	const tab = evaluateTab ? 1 : 0;
	return (
		<main className="lab-page">
			<header>
				<div>
					<h1>Model Lab</h1>
					<p>
						{user} ·{" "}
						{info ? `${info.matched} matched ratings` : "Checking ratings…"} ·
						Using {name(model)}
					</p>
				</div>
				<div className="lab-choice">
					<button
						type="button"
						disabled={!!busy}
						aria-pressed={!evaluateTab}
						onClick={() => {
							setEvaluateTab(false);
							setError("");
						}}
					>
						<Brain size={17} />
						Train
					</button>
					<button
						type="button"
						disabled={!!busy}
						aria-pressed={evaluateTab}
						onClick={() => {
							setEvaluateTab(true);
							setError("");
						}}
					>
						<ChartNoAxesCombined size={17} />
						Evaluate
					</button>
				</div>
			</header>
			{info?.available_models.length ? (
				<div className="lab-saved">
					<small>Saved models</small>
					{info.available_models.map((id) => (
						<button
							type="button"
							key={id}
							disabled={!!busy}
							title="Use for recommendations"
							aria-pressed={id === model}
							onClick={() => onUse(id)}
						>
							{name(id)}
							{id === "auto" &&
								info.training?.auto?.selection &&
								` · ${name(info.training.auto.selection.winner)}`}
						</button>
					))}
				</div>
			) : null}
			{[false, true].map((testing, i) => (
				<form
					key={testing ? "evaluate" : "train"}
					aria-label={testing ? "Evaluate models" : "Train model"}
					hidden={testing !== evaluateTab}
					onInvalid={(e) => {
						const details = (e.target as HTMLElement).closest("details");
						if (details) details.open = true;
					}}
					onSubmit={testing ? onEvaluate : onTrain}
				>
					<fieldset className="lab-body" disabled={!!busy} key={revision[i]}>
						{testing ? (
							<EvaluateFields info={info} />
						) : (
							<TrainFields model={model} info={info} />
						)}
					</fieldset>
					{error && <p role="alert">{error}</p>}
					<footer>
						<button
							type="button"
							disabled={!!busy}
							onClick={() => {
								setError("");
								reset((rev) =>
									rev.map((n, index) => (index === tab ? n + 1 : n)),
								);
							}}
						>
							<RotateCcw size={16} />
							Reset
						</button>
						{busy && (
							<small role="status">This can take several minutes.</small>
						)}
						<button type="submit" disabled={!!busy} className="primary">
							{busy ? (
								<LoaderCircle className="motion-safe:animate-spin" size={17} />
							) : (
								<Play size={16} />
							)}
							{busy || (testing ? "Run evaluation" : "Train model")}
						</button>
					</footer>
				</form>
			))}
			<div tabIndex={-1} ref={resultRef} className="lab-output">
				{evaluateTab
					? report && <Results data={report} />
					: trained && <TrainingResult data={trained} onUse={onUse} />}
			</div>
		</main>
	);
}
