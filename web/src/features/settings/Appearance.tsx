import { Check, Grid2X2, Grid3X3, List } from "lucide-react";
import { useState } from "react";
import {
	getListView,
	getPrefs,
	type Prefs,
	saveListView,
	setPrefs,
} from "@/lib/prefs";

export function Appearance() {
	const [prefs, set] = useState(getPrefs);
	const [list, setList] = useState(getListView);
	const [failed, setFailed] = useState(false);
	function change(patch: Partial<Prefs>) {
		const next = { ...prefs, ...patch };
		if (setPrefs(next)) {
			set(next);
			setFailed(false);
		} else setFailed(true);
	}
	const layout = list ? "List" : prefs.dense ? "Compact" : "Grid";
	return (
		<>
			<h2>Appearance</h2>
			<p>Changes save automatically for all profiles in this browser.</p>
			<fieldset>
				<legend>Title language</legend>
				<p>Uses the default title when a translation is missing.</p>
				<div className="setting-options">
					{(["default", "romaji", "native"] as const).map((value, i) => (
						<button
							key={value}
							type="button"
							aria-pressed={prefs.title === value}
							onClick={() => change({ title: value })}
						>
							{prefs.title === value && <Check />}
							{["Default", "Romaji", "Native"][i]}
						</button>
					))}
				</div>
			</fieldset>
			<fieldset>
				<legend>Recommendation layout</legend>
				<p>
					Compact fits more posters per row. List shows scores and details
					beside each cover.
				</p>
				<div className="setting-options layouts">
					{[Grid2X2, Grid3X3, List].map((Icon, i) => {
						const label = ["Grid", "Compact", "List"][i];
						return (
							<button
								key={label}
								type="button"
								aria-pressed={layout === label}
								onClick={() => {
									if (!saveListView(i === 2)) {
										setFailed(true);
										return;
									}
									setList(i === 2);
									setFailed(false);
									if (i !== 2) change({ dense: i === 1 });
								}}
							>
								<Icon />
								{label}
							</button>
						);
					})}
				</div>
			</fieldset>
			{failed && (
				<p role="alert">
					Couldn’t save changes. Check browser storage permissions.
				</p>
			)}
		</>
	);
}
