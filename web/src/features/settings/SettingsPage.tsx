import {
	Activity,
	CheckCircle2,
	CircleAlert,
	Image,
	Library,
	LoaderCircle,
	Palette,
	RefreshCw,
	Settings2,
	UserRound,
	UserRoundPlus,
} from "lucide-react";
import { Tabs } from "radix-ui";
import { useCallback, useEffect, useRef, useState } from "react";
import {
	Identity,
	RecentProfiles,
	useUpdatePicture,
} from "@/components/Profile";
import { type Artwork, health, type Info, manage, read } from "@/lib/api";
import { forget } from "@/lib/prefs";
import { Appearance } from "./Appearance";
import { ConfirmAction } from "./ConfirmAction";
import "./settings.css";

type ProfileInfo = Info & { total_cached_media: number };
const sections = [
	["Profile", UserRound],
	["Appearance", Palette],
	["Catalog", Library],
	["Advanced", Settings2],
] as const;

export default function SettingsPage({
	user,
	onSwitch,
}: {
	user: string;
	onSwitch: (user: string) => void;
}) {
	const updatePicture = useUpdatePicture();
	const [info, setInfo] = useState<ProfileInfo>();
	const [loadError, setLoadError] = useState("");
	const [limit, setLimit] = useState<string | null>(null);
	const [encoder, setEncoder] = useState("minilm");
	const [busy, setBusy] = useState(false);
	const [notice, setNotice] = useState<{ message: string; error?: boolean }>();
	const request = useRef(0);
	const path = `users/${encodeURIComponent(user)}`;
	const load = useCallback(async () => {
		const id = ++request.current;
		setLoadError("");
		try {
			const data = await read<ProfileInfo>(user, "info");
			if (id === request.current) {
				setInfo(data);
				updatePicture(data);
			}
		} catch (e) {
			if (id === request.current) setLoadError((e as Error).message);
		}
	}, [user, updatePicture]);
	useEffect(() => {
		load();
		return () => {
			request.current++;
		};
	}, [load]);

	async function run(
		message: string,
		task: () => Promise<string>,
		reload = false,
	) {
		setBusy(true);
		setNotice({ message });
		try {
			setNotice({ message: await task() });
			if (reload) await load();
		} catch (e) {
			setNotice({ message: (e as Error).message, error: true });
		} finally {
			setBusy(false);
		}
	}
	const sync = (force: boolean) =>
		run(
			"Syncing your AniList library…",
			async () => {
				const result = await manage<{ total_user_entries: number }>(
					`${path}/sync`,
					{ force },
				);
				return `Synced ${result.total_user_entries} list entries.`;
			},
			true,
		);
	const size = limit ?? String(info?.total_cached_media || 2000);
	const smaller = !!size && Number(size) < (info?.total_cached_media ?? 0);
	return (
		<main className="settings">
			<header>
				<h1>Settings</h1>
				<button
					disabled={busy}
					type="button"
					onClick={() =>
						run("Checking backend…", async () => {
							if (!(await health()))
								throw new Error("Backend returned an error.");
							return "Backend is reachable.";
						})
					}
				>
					<Activity />
					Check backend
				</button>
			</header>
			<Tabs.Root
				defaultValue="Profile"
				className="settings-layout"
				onValueChange={() => {
					if (!busy) setNotice(undefined);
				}}
			>
				<Tabs.List aria-label="Settings sections">
					{sections.map(([label, Icon]) => (
						<Tabs.Trigger key={label} value={label}>
							<Icon />
							{label}
						</Tabs.Trigger>
					))}
				</Tabs.List>
				<div className="settings-pane">
					{loadError && (
						<div role="alert">
							{loadError}
							<button type="button" onClick={load}>
								Retry
							</button>
						</div>
					)}
					{notice && (
						<div role={notice.error ? "alert" : "status"}>
							{busy ? (
								<LoaderCircle className="motion-safe:animate-spin" />
							) : notice.error ? (
								<CircleAlert />
							) : (
								<CheckCircle2 />
							)}
							{notice.message}
						</div>
					)}
					<Tabs.Content value="Profile">
						<Identity user={user} subtitle="AniList profile" />
						<div className="setting-row">
							<div>
								<h2>AniList sync</h2>
								<p>
									{info
										? info.synced_at
											? `Last synced ${new Date(info.synced_at).toLocaleString()}`
											: "No sync yet"
										: loadError
											? "Sync status unavailable"
											: "Checking sync status…"}
								</p>
							</div>
							<button
								className="primary"
								type="button"
								disabled={busy}
								onClick={() => sync(false)}
							>
								<RefreshCw />
								Sync now
							</button>
						</div>
						{info && (
							<dl>
								{[
									["List entries", info.total_user_entries],
									["Rated", info.rated],
									["Matched ratings", info.matched],
								].map(([label, n]) => (
									<div key={label}>
										<dt>{label}</dt>
										<dd>{n.toLocaleString()}</dd>
									</div>
								))}
							</dl>
						)}
						<div className="setting-row">
							<div>
								<h3>Profile artwork</h3>
								<p>Update your avatar and banner without syncing your list.</p>
							</div>
							<button
								type="button"
								disabled={busy}
								onClick={() =>
									run("Refreshing profile…", async () => {
										const data = await manage<Artwork>(`${path}/sync`, {
											profile_only: true,
										});
										updatePicture(data);
										return "Profile artwork updated.";
									})
								}
							>
								<Image />
								Refresh profile
							</button>
						</div>
						<div className="setting-row">
							<div>
								<h3>Switch profile</h3>
								<p>
									Choose a recent profile or enter another AniList username.
								</p>
							</div>
							<button type="button" onClick={() => onSwitch("")}>
								<UserRoundPlus />
								Another user
							</button>
						</div>
						<RecentProfiles except={user} onPick={onSwitch} />
					</Tabs.Content>
					<Tabs.Content value="Appearance">
						<Appearance />
					</Tabs.Content>
					<Tabs.Content value="Catalog">
						<h2>Shared catalog</h2>
						<p>
							{info &&
								`${info.total_cached_media.toLocaleString()} titles available. `}
							Refreshing replaces the recommendation pool for every local
							profile. Larger catalogs offer more choices and take longer to
							download.
						</p>
						<form
							onSubmit={(e) => {
								e.preventDefault();
								run(
									"Refreshing the shared catalog…",
									async () => {
										const result = await manage<{ total_cached_media: number }>(
											"catalog",
											{ limit: Number(size) },
										);
										setLimit(null);
										return `Catalog updated to ${result.total_cached_media.toLocaleString()} titles.`;
									},
									true,
								);
							}}
						>
							<label>
								Target size · 1–10,000
								<input
									type="number"
									required
									min={1}
									max={10000}
									disabled={busy}
									value={size}
									onChange={(e) => setLimit(e.target.value)}
								/>
							</label>
							<button type="submit" className="primary" disabled={busy}>
								Refresh catalog
							</button>
						</form>
						{smaller && (
							<p className="text-amber-200">
								This will shrink the shared catalog.
							</p>
						)}
						<div className="setting-divider">
							<h2>Synopsis similarity</h2>
							<p>
								Build a story index for Discover and Model Lab. The first build
								downloads the encoder. Update the index after changing the
								catalog.
							</p>
						</div>
						<div className="setting-actions">
							<label>
								Encoder
								<select
									value={encoder}
									disabled={busy}
									onChange={(e) => setEncoder(e.target.value)}
								>
									<option value="minilm">MiniLM</option>
									<option value="bge">BGE</option>
								</select>
							</label>
							<button
								type="button"
								disabled={busy}
								onClick={() =>
									run(
										`Building the ${encoder === "bge" ? "BGE" : "MiniLM"} index…`,
										async () => {
											const result = await manage<{
												count: number;
												new: number;
											}>("embed", { encoder });
											return `Indexed ${result.count} anime, including ${result.new} new entries.`;
										},
									)
								}
							>
								Build or update
							</button>
						</div>
					</Tabs.Content>
					<Tabs.Content value="Advanced">
						<h2>Advanced actions</h2>
						<p>
							These actions affect the local profile for {user}. Your AniList
							account stays unchanged.
						</p>
						<div className="setting-row">
							<div>
								<h3>Replace local list</h3>
								<p>
									Allow an empty AniList response to overwrite a saved list. Use
									regular sync for routine updates.
								</p>
							</div>
							<ConfirmAction
								label="Force sync"
								title={`Replace ${user}’s local list?`}
								description="If AniList returns no entries, your saved list will be emptied."
								busy={busy}
								onConfirm={() => sync(true)}
							/>
						</div>
						<div className="setting-row">
							<div>
								<h3>Remove local data</h3>
								<p>
									Delete this profile’s list, models, feedback and benchmarks.
									The shared catalog stays available.
								</p>
							</div>
							<ConfirmAction
								label="Remove data"
								title={`Delete ${user}’s local data?`}
								description="Your saved list, models, feedback and benchmarks will be permanently removed from this device. This can’t be undone."
								busy={busy}
								onConfirm={() =>
									run("Removing local data…", async () => {
										await manage(`${path}/clear`, { yes: true });
										forget(user);
										onSwitch("");
										return "Local profile removed.";
									})
								}
							/>
						</div>
					</Tabs.Content>
				</div>
			</Tabs.Root>
		</main>
	);
}
