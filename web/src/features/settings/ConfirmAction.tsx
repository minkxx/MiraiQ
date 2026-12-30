import { TriangleAlert } from "lucide-react";
import { AlertDialog } from "radix-ui";
export function ConfirmAction({
	label,
	title,
	description,
	onConfirm,
	busy,
}: {
	label: string;
	title: string;
	description: string;
	onConfirm: () => void;
	busy: boolean;
}) {
	return (
		<AlertDialog.Root>
			<AlertDialog.Trigger disabled={busy} className="setting-danger">
				{label}
			</AlertDialog.Trigger>
			<AlertDialog.Portal>
				<AlertDialog.Overlay className="setting-shade" />
				<AlertDialog.Content className="setting-confirm">
					<TriangleAlert className="text-rose-300" />
					<AlertDialog.Title>{title}</AlertDialog.Title>
					<AlertDialog.Description>{description}</AlertDialog.Description>
					<div className="setting-actions">
						<AlertDialog.Cancel>Cancel</AlertDialog.Cancel>
						<AlertDialog.Action
							className="setting-danger"
							disabled={busy}
							onClick={onConfirm}
						>
							{label}
						</AlertDialog.Action>
					</div>
				</AlertDialog.Content>
			</AlertDialog.Portal>
		</AlertDialog.Root>
	);
}
