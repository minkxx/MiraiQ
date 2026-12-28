"use client";
import { Film, Play } from "lucide-react";
import * as React from "react";
import type { View } from "@/components/layout/Navbar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
	Card,
	CardContent,
	CardFooter,
	CardHeader,
	CardTitle,
} from "@/components/ui/card";
import {
	Empty,
	EmptyContent,
	EmptyDescription,
	EmptyHeader,
	EmptyMedia,
	EmptyTitle,
} from "@/components/ui/empty";
import {
	Select,
	SelectContent,
	SelectGroup,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { useToast } from "@/hooks/use-toast";
import { api } from "@/lib/api";

type RecommendationsProps = {
	username: string;
	setView: (view: View) => void;
};

type Anime = {
	id?: number | string;
	title?: string;
	score?: number;
	genres?: unknown[];
	image_url?: string;
	[key: string]: unknown;
};

export function Recommendations({ username, setView }: RecommendationsProps) {
	const [models, setModels] = React.useState<string[]>([]);
	const [model, setModel] = React.useState("");
	const [recommendations, setRecommendations] = React.useState<Anime[]>([]);
	const [loading, setLoading] = React.useState(false);
	const { toast } = useToast();

	React.useEffect(() => {
		if (!username) return;
		api
			.listModels(username)
			.then((data: unknown) => {
				const arr = (data as { models?: unknown[] }).models ?? [];
				setModels(arr.filter((m): m is string => typeof m === "string"));
			})
			.catch(() => {
				toast("Failed to load models", { variant: "destructive" });
			});
	}, [username, toast]);

	const handleRecommend = async () => {
		if (!username || !model) return;
		setLoading(true);
		try {
			const result = await api.recommend(username, {
				model_name: model,
				n: 10,
			});
			const recs =
				(result as { recommendations?: unknown[] }).recommendations ?? [];
			setRecommendations(
				recs.filter((r): r is Anime => r !== null && typeof r === "object"),
			);
		} catch (err) {
			toast("Recommendations failed", {
				variant: "destructive",
				description: err instanceof Error ? err.message : String(err),
			});
		} finally {
			setLoading(false);
		}
	};

	const posterUrl = (rec: Anime) =>
		rec.image_url ??
		(rec.id !== undefined ? `https://img.anili.st/media/${rec.id}` : "");

	return (
		<div className="flex flex-col gap-6">
			<div className="flex items-center justify-between">
				<div>
					<h1 className="font-heading text-2xl font-bold tracking-tight">
						Recommendations
					</h1>
					<p className="text-muted-foreground">
						Anime picked for you from your synced AniList history.
					</p>
				</div>
				<Button onClick={() => setView("dashboard")} variant="outline">
					<Film data-icon="inline-start" />
					Back to dashboard
				</Button>
			</div>

			<Card className="grid md:grid-cols-4 gap-4">
				<CardHeader className="grid-row-span-2">
					<CardTitle className="text-sm">Model</CardTitle>
				</CardHeader>
				<CardContent className="grid-row-span-2 flex flex-col gap-2">
					<Select
						value={model}
						onValueChange={(value) => {
							setModel(value);
						}}
						disabled={loading || models.length === 0}
					>
						<SelectTrigger className="w-full">
							<SelectValue placeholder="Select a trained model" />
						</SelectTrigger>
						<SelectContent position="popper">
							<SelectGroup>
								{models.length === 0 ? (
									<SelectItem disabled value="" key="none">
										No models available
									</SelectItem>
								) : (
									models.map((m) => (
										<SelectItem key={m} value={m}>
											{m}
										</SelectItem>
									))
								)}
							</SelectGroup>
						</SelectContent>
					</Select>
				</CardContent>
				<CardFooter>
					<Button
						onClick={handleRecommend}
						disabled={loading || !model || models.length === 0}
						className="w-full"
					>
						{loading ? (
							"Generating…"
						) : (
							<>
								<Play data-icon="inline-start" />
								Get recommendations
							</>
						)}
					</Button>
				</CardFooter>
			</Card>

			{loading && recommendations.length === 0 ? (
				<div className="grid md:grid-cols-3 gap-4">
					{[1, 2, 3, 4, 5, 6].map((n) => (
						<Card key={n}>
							<CardContent className="flex flex-col gap-3 p-4">
								<Skeleton className="h-32 w-full rounded-xl" />
								<Separator />
								<Skeleton className="h-4 w-3/4" />
								<Skeleton className="h-4 w-1/2" />
							</CardContent>
						</Card>
					))}
				</div>
			) : recommendations.length > 0 ? (
				<div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
					{recommendations.map((rec, i) => {
						const url = posterUrl(rec);
						return (
							<Card key={String(rec.id ?? rec.title ?? i)}>
								<CardContent className="p-3">
									{url ? (
										<img
											src={url}
											alt={String(rec.title ?? "Anime")}
											className="aspect-video w-full rounded-lg overflow-hidden object-cover mb-3"
											loading="lazy"
											decoding="async"
										/>
									) : (
										<div className="aspect-video w-full rounded-lg bg-muted mb-3 flex items-center justify-center">
											<Film
												data-icon="inline-start"
												className="text-muted-foreground"
											/>
										</div>
									)}
									<CardTitle className="line-clamp-2 text-sm leading-snug">
										{rec.title ?? "Unknown title"}
									</CardTitle>
									<div className="flex items-center gap-2">
										<Badge variant="outline">
											{typeof rec.score === "number"
												? rec.score.toFixed(1)
												: "--"}
										</Badge>
										<Badge variant="secondary">
											{Array.isArray(rec.genres)
												? rec.genres.join(" · ")
												: "--"}
										</Badge>
									</div>
								</CardContent>
							</Card>
						);
					})}
				</div>
			) : (
				<Empty>
					<EmptyHeader>
						<EmptyMedia variant="icon">
							<Film data-icon="inline-start" />
						</EmptyMedia>
						<EmptyTitle>No recommendations yet</EmptyTitle>
						<EmptyDescription>
							Train a model first, then generate recommendations from your
							synced list.
						</EmptyDescription>
					</EmptyHeader>
					<EmptyContent>
						<Button onClick={() => setView("train")}>
							<Play data-icon="inline-start" />
							Train model
						</Button>
					</EmptyContent>
				</Empty>
			)}
		</div>
	);
}
