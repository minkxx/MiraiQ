"use client";
import { Clock, Play, Settings } from "lucide-react";
import * as React from "react";
import type { View } from "@/components/layout/Navbar";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
	Card,
	CardContent,
	CardDescription,
	CardHeader,
	CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { useToast } from "@/hooks/use-toast";
import { api } from "@/lib/api";

type DashboardProps = {
	username: string;
	setView: (view: View) => void;
};

export function Dashboard({ username, setView }: DashboardProps) {
	const [info, setInfo] = React.useState<{ [key: string]: unknown } | null>(
		null,
	);
	const [models, setModels] = React.useState<string[]>([]);
	const [loading, setLoading] = React.useState(false);
	const { toast } = useToast();

	React.useEffect(() => {
		if (!username) return;
		setLoading(true);
		api
			.userInfo(username)
			.then((data: unknown) => {
				setInfo(data as { [key: string]: unknown });
				setModels(
					(
						(data as { available_models?: unknown[] }).available_models ?? []
					).filter((m): m is string => typeof m === "string"),
				);
			})
			.catch(() => {
				toast("Failed to load profile", { variant: "destructive" });
			})
			.finally(() => setLoading(false));
	}, [username, toast]);

	return (
		<div className="space-y-6">
			<div className="flex items-center justify-between">
				<h1 className="font-heading text-2xl font-bold tracking-tight">
					Dashboard
				</h1>
			</div>

			{loading ? (
				<div className="h-96 flex items-center justify-center">
					<Skeleton className="h-8 w-3/4" />
				</div>
			) : (
				<>
					<Card>
						<CardHeader>
							<CardTitle>Profile</CardTitle>
							<CardDescription>Your AniList synced data</CardDescription>
						</CardHeader>
						<CardContent className="grid md:grid-cols-4 gap-4 items-center">
							<div className="flex flex-col items-center gap-2">
								<Avatar className="size-16">
									<AvatarFallback>
										{username.slice(0, 2).toUpperCase()}
									</AvatarFallback>
								</Avatar>
								<span className="font-semibold">{username}</span>
							</div>
							<div className="flex flex-col items-center gap-1">
								<span className="text-2xl font-bold">
									{String(info?.total_user_entries ?? "--")}
								</span>
								<span className="text-xs text-muted-foreground">
									Anime entries
								</span>
							</div>
							<Separator orientation="vertical" className="self-stretch" />
							<div className="flex flex-col items-center gap-1">
								<span className="text-sm font-medium">
									{info?.synced_at
										? new Date(String(info.synced_at)).toLocaleDateString()
										: "--"}
								</span>
								<span className="text-xs text-muted-foreground">
									Last synced
								</span>
							</div>
							<Separator orientation="vertical" className="self-stretch" />
							<div className="flex flex-col items-center gap-1">
								<Badge variant="outline">
									{models.length} model{models.length !== 1 ? "s" : ""}
								</Badge>
								<span className="text-xs text-muted-foreground">Available</span>
							</div>
						</CardContent>
					</Card>

					<Card>
						<CardHeader>
							<CardTitle>Quick Actions</CardTitle>
						</CardHeader>
						<CardContent className="grid md:grid-cols-3 gap-4">
							<Button onClick={() => setView("train")} className="w-full">
								<Settings className="size-4 mr-2" /> Train Model
							</Button>
							<Button
								onClick={() => setView("recommendations")}
								className="w-full"
							>
								<Play className="size-4 mr-2" /> Get Recommendations
							</Button>
							<Button
								onClick={() => window.location.reload()}
								className="w-full"
							>
								<Clock className="size-4 mr-2" /> Refresh
							</Button>
						</CardContent>
					</Card>
				</>
			)}
		</div>
	);
}
