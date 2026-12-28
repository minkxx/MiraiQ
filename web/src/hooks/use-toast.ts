"use client";

import { useCallback } from "react";

import { toast as sonnerToast } from "sonner";

export type ToastVariant = "default" | "destructive" | "success" | "error";

export function useToast() {
	const toast = useCallback(
		(
			title: string,
			options?: { description?: string; variant?: ToastVariant },
		) => {
			const toastOptions: Parameters<typeof sonnerToast>[1] = {};
			if (options?.description) toastOptions.description = options.description;
			if (options?.variant === "destructive" || options?.variant === "error") {
				sonnerToast.error(title, toastOptions);
			} else if (options?.variant === "success") {
				sonnerToast.success(title, toastOptions);
			} else {
				sonnerToast(title, toastOptions);
			}
		},
		[],
	);

	return { toast };
}
