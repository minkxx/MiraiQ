"use client";
import { Play } from "lucide-react";
import * as React from "react";
import type { View } from "@/components/layout/Navbar";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { useToast } from "@/hooks/use-toast";
import { api } from "@/lib/api";

type HomeProps = {
	setView: (view: View) => void;
	setUsername: (v: string) => void;
};

export function Home({ setView, setUsername }: HomeProps) {
	const [username, setUsernameLocal] = React.useState("");
	const [info, setInfo] = React.useState<{ [key: string]: unknown } | null>(
		null,
	);
	const [loading, setLoading] = React.useState(false);
	const { toast } = useToast();

	const handleSync = async (e: React.FormEvent) => {
		e.preventDefault();
		const name = username.trim();
		if (!name) return;
		setLoading(true);
		try {
			await api.syncUser(name);
			const info = await api.userInfo(name);
			setInfo(info as { [key: string]: unknown });
			setUsername(name);
			toast("Synced", { description: `AniList list for ${name} synced.` });
		} catch (err) {
			toast("Sync failed", {
				variant: "destructive",
				description: err instanceof Error ? err.message : String(err),
			});
		} finally {
			setLoading(false);
		}
	};

	return (
		<div className="space-y-6">
			<section className="rounded-2xl bg-card p-6 md:p-8 border border-border shadow-sm">
				<div className="flex flex-col md:flex-row md:items-center gap-4">
					<div className="flex-1">
						<h1 className="font-heading text-2xl font-bold tracking-tight">
							MiraiQ
						</h1>
						<p className="text-muted-foreground mt-1">
							Discover anime recommendations built from your AniList history.
						</p>
					</div>
					<div className="flex flex-col sm:flex-row gap-3 w-full sm:w-auto">
						<Input
							placeholder="AniList username"
							value={username}
							onChange={(e) => setUsernameLocal(e.target.value)}
							className="flex-1"
						/>
						<Button
							onClick={handleSync}
							disabled={loading}
							className="w-full sm:w-auto"
						>
							{loading ? "Syncing…" : "Sync user"}
						</Button>
					</div>
				</div>
			</section>

			{info !== null && info.exists === true && (
				<section className="space-y-4">
					<div className="flex items-center justify-between">
						<h2 className="font-heading text-lg font-semibold">Your profile</h2>
						<Button
							onClick={() => setView("recommendations")}
							className="flex items-center gap-2"
						>
							<Play className="size-4" /> Get recommendations
						</Button>
					</div>
					<Card className="grid md:grid-cols-4 gap-4 items-center">
						<div className="flex flex-col items-center gap-2">
							<Avatar className="size-16">
								<AvatarFallback>
									{String(username).slice(0, 2).toUpperCase()}
								</AvatarFallback>
							</Avatar>
							<span className="font-semibold">{username}</span>
						</div>
						<div className="flex flex-col items-center gap-1">
							<span className="text-2xl font-bold">
								{String(info.total_user_entries ?? "--")}
							</span>
							<span className="text-xs text-muted-foreground">
								Anime entries
							</span>
						</div>
						<Separator orientation="vertical" className="self-stretch" />
						<div className="flex flex-col items-center gap-1">
							<span className="text-sm font-medium">
								{info.synced_at
									? new Date(String(info.synced_at)).toLocaleDateString()
									: "--"}
							</span>
							<span className="text-xs text-muted-foreground">Last synced</span>
						</div>
						<Separator orientation="vertical" className="self-stretch" />
						<div className="flex flex-col items-center gap-1">
							<Badge variant="outline">
								{(info.available_models as unknown[] | undefined)?.length ?? 0}{" "}
								model trained
							</Badge>
							<span className="text-xs text-muted-foreground">Available</span>
						</div>
					</Card>
				</section>
			)}

			{!info && (
				<section className="rounded-2xl bg-card p-6 border border-border shadow-sm">
					<p className="text-muted-foreground">
						Enter your AniList username above to sync your anime list and get
						started with recommendations.
					</p>
				</section>
			)}
		</div>
	);
}
