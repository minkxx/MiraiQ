"use client";
import { ArrowLeft, Play, Settings } from "lucide-react";
import * as React from "react";
import type { View } from "@/components/layout/Navbar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
	Card,
	CardContent,
	CardDescription,
	CardFooter,
	CardHeader,
	CardTitle,
} from "@/components/ui/card";
import {
	Empty,
	EmptyDescription,
	EmptyHeader,
	EmptyMedia,
	EmptyTitle,
} from "@/components/ui/empty";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { useToast } from "@/hooks/use-toast";
import { api } from "@/lib/api";

type TrainProps = {
	username: string;
	setView: (view: View) => void;
};

type TrainResult = {
	model?: string;
	train_rmse?: number;
	cv_rmse?: number;
	n_samples?: number;
	n_features?: number;
	[key: string]: unknown;
};

export function Train({ username, setView }: TrainProps) {
	const [models, setModels] = React.useState<string[]>([]);
	const [modelName, setModelName] = React.useState("gbr");
	const [minRatings, setMinRatings] = React.useState(5);
	const [tagThreshold, setTagThreshold] = React.useState(0.1);
	const [result, setResult] = React.useState<TrainResult | null>(null);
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

	const handleTrain = async (e: React.FormEvent) => {
		e.preventDefault();
		setLoading(true);
		setResult(null);
		try {
			const data = await api.trainModel(username, {
				model_name: modelName,
				min_ratings: minRatings,
				tag_threshold: tagThreshold,
			});
			setResult(data as TrainResult);
			toast("Model trained", {
				description: `RMSE: ${(data as TrainResult).train_rmse?.toFixed(3) ?? "n/a"}`,
			});
		} catch (err) {
			toast("Training failed", {
				variant: "destructive",
				description: err instanceof Error ? err.message : String(err),
			});
		} finally {
			setLoading(false);
		}
	};

	return (
		<div className="flex flex-col gap-6">
			<div className="flex items-center gap-2">
				<Button
					onClick={() => setView("dashboard")}
					variant="outline"
					size="icon"
					aria-label="Back to dashboard"
				>
					<ArrowLeft data-icon="inline-start" />
				</Button>
				<div>
					<h1 className="font-heading text-2xl font-bold tracking-tight">
						Train Model
					</h1>
					<p className="text-muted-foreground">
						Train a recommendation model on your synced AniList list.
					</p>
				</div>
			</div>

			<form onSubmit={handleTrain} className="grid md:grid-cols-3 gap-6">
				<Card className="col-span-full">
					<CardHeader>
						<CardTitle>Configuration</CardTitle>
						<CardDescription>
							Model name and training parameters for your userlist.
						</CardDescription>
					</CardHeader>
					<CardContent className="flex flex-col gap-4">
						<div className="flex flex-col gap-2">
							<label
								htmlFor="model-name"
								className="text-sm font-medium text-foreground"
							>
								Model name
							</label>
							<Input
								id="model-name"
								value={modelName}
								onChange={(e) => setModelName(e.target.value)}
							/>
						</div>
						<div className="flex flex-col gap-2">
							<label
								htmlFor="min-ratings"
								className="text-sm font-medium text-foreground"
							>
								Min ratings per anime
							</label>
							<Input
								id="min-ratings"
								type="number"
								min="1"
								value={String(minRatings)}
								onChange={(e) => setMinRatings(Number(e.target.value) || 0)}
							/>
						</div>
						<div className="flex flex-col gap-2">
							<label
								htmlFor="tag-threshold"
								className="text-sm font-medium text-foreground"
							>
								Tag threshold
							</label>
							<Input
								id="tag-threshold"
								type="number"
								min="0"
								step="0.01"
								value={String(tagThreshold)}
								onChange={(e) => setTagThreshold(Number(e.target.value) || 0)}
							/>
						</div>
						<Separator />
						<div className="flex items-center gap-2">
							<Badge variant="outline">{models.length} existing</Badge>
							<span className="text-sm text-muted-foreground">
								trained models
							</span>
						</div>
					</CardContent>
					<CardFooter>
						<Button type="submit" disabled={loading} className="w-full">
							{loading ? (
								"Training…"
							) : (
								<>
									<Play data-icon="inline-start" />
									Start training
								</>
							)}
						</Button>
					</CardFooter>
				</Card>

				{loading ? (
					<Card className="col-span-full">
						<CardContent className="flex items-center justify-center p-8">
							<Skeleton className="h-8 w-3/4" />
						</CardContent>
					</Card>
				) : result ? (
					<Card className="col-span-full">
						<CardHeader>
							<CardTitle>Training complete</CardTitle>
						</CardHeader>
						<CardContent className="grid md:grid-cols-4 gap-4 items-center">
							<div className="flex flex-col items-center gap-1">
								<span className="text-2xl font-bold">
									{result.model ?? "--"}
								</span>
								<span className="text-xs text-muted-foreground">Model</span>
							</div>
							<Separator orientation="vertical" className="self-stretch" />
							<div className="flex flex-col items-center gap-1">
								<span className="text-2xl font-bold">
									{result.train_rmse?.toFixed(3) ?? "--"}
								</span>
								<span className="text-xs text-muted-foreground">
									Train RMSE
								</span>
							</div>
							<Separator orientation="vertical" className="self-stretch" />
							<div className="flex flex-col items-center gap-1">
								<span className="text-2xl font-bold">
									{result.cv_rmse?.toFixed(3) ?? "--"}
								</span>
								<span className="text-xs text-muted-foreground">CV RMSE</span>
							</div>
							<Separator orientation="vertical" className="self-stretch" />
							<div className="flex flex-col items-center gap-1">
								<span className="text-2xl font-bold">
									{result.n_samples ?? "--"}
								</span>
								<span className="text-xs text-muted-foreground">Samples</span>
							</div>
						</CardContent>
					</Card>
				) : (
					<Empty className="col-span-full">
						<EmptyHeader>
							<EmptyMedia variant="icon">
								<Settings data-icon="inline-start" />
							</EmptyMedia>
							<EmptyTitle>No training results yet</EmptyTitle>
							<EmptyDescription>
								Configure and train a model to see results here.
							</EmptyDescription>
						</EmptyHeader>
					</Empty>
				)}
			</form>
		</div>
	);
}
