import { MotionConfig, motion } from "motion/react";
import { lazy, Suspense, useState } from "react";
import { toast } from "sonner";
import { Header } from "@/components/Header";
import { ProfileProvider } from "@/components/Profile";
import { Discover } from "@/features/discover/Discover";
import { DEFAULTS } from "@/features/discover/Filters";
import { LabPage } from "@/features/lab/LabPage";
import { TastePage } from "@/features/taste/TastePage";
import { Welcome } from "@/features/welcome/Welcome";
import { go, useRoute } from "@/lib/navigation";
import { getModel, saveModel } from "@/lib/prefs";

const SettingsPage = lazy(() => import("@/features/settings/SettingsPage"));
export function App() {
	const route = useRoute();
	return (
		<ProfileProvider key={route.user} user={route.user}>
			<Profile route={route} />
		</ProfileProvider>
	);
}
function Profile({ route }: { route: ReturnType<typeof useRoute> }) {
	const { user, mode, ref, detail } = route;
	const [model, setModel] = useState(() => getModel(user));
	function selectModel(id: string) {
		saveModel(user, id);
		setModel(id);
	}
	const page = !user
		? "welcome"
		: ["taste", "settings", "lab"].includes(mode)
			? mode
			: "discover";
	return (
		<MotionConfig reducedMotion="user">
			{user && <Header user={user} page={page} />}
			<motion.div
				key={page + user}
				initial={{ opacity: 0, y: 6 }}
				animate={{ opacity: 1, y: 0 }}
				transition={{ duration: 0.25 }}
			>
				{user && mode === "settings" ? (
					<Suspense
						fallback={
							<p role="status" className="wrap py-8">
								Loading settings…
							</p>
						}
					>
						<SettingsPage
							key={user}
							user={user}
							onSwitch={(next) => go(next)}
						/>
					</Suspense>
				) : user && mode === "lab" ? (
					<LabPage
						user={user}
						model={model}
						onUse={(id) => {
							selectModel(id);
							go(user);
						}}
					/>
				) : user && mode === "taste" ? (
					<TastePage
						model={model}
						key={user}
						user={user}
						onDifferent={() => go(user, "different")}
						onPick={(category, term) => {
							// Start from clean filters so the chosen preference is what gets shown.
							try {
								localStorage.setItem(
									"miraiq:filters",
									JSON.stringify({
										...DEFAULTS,
										[`include_${category}s`]: [term],
									}),
								);
							} catch {
								toast.error("Couldn’t save that filter in this browser");
							}
							go(user);
						}}
					/>
				) : user ? (
					<Discover
						key={model}
						model={model}
						onModel={selectModel}
						user={user}
						mode={mode}
						refId={ref}
						detail={detail}
					/>
				) : (
					<Welcome />
				)}
			</motion.div>
		</MotionConfig>
	);
}
