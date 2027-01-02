// Estica o timeout hardcoded de 4 s do classificador de auto-thinking do OMP.
//
// O `ModelControls` arma um AbortController de 4000 ms (#AUTO_THINKING_TIMEOUT_MS)
// antes de chamar o judge (modelRoles.judge) para escolher o effort no modo auto.
// Esse valor nao e setting; a extensao embrulha applyAutoThinkingLevel e troca o
// setTimeout(4000) sincrono por 600000 ms, restaurando o global no finally.
//
// API interna: o deep import e o metodo podem mudar entre versoes do OMP. Se
// quebrar, cai no catch, loga um warn e a extensao vira no-op (volta o 4 s).
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

const ORIGINAL_MS = 4000;
const REPLACEMENT_MS = 600000;
const DEBUG = process.env.OMP_AUTO_THINKING_TIMEOUT_DEBUG === "1";

export default async function (pi: ExtensionAPI) {
	try {
		const { ModelControls } = await import("@oh-my-pi/pi-coding-agent/session/model-controls");
		const orig = ModelControls.prototype.applyAutoThinkingLevel;
		if (typeof orig !== "function") {
			pi.logger.warn("auto-thinking-timeout: applyAutoThinkingLevel ausente; extensao inativa");
			return;
		}
		ModelControls.prototype.applyAutoThinkingLevel = function (promptText: string, generation: number, solutionSpace?: string) {
			const realSetTimeout = globalThis.setTimeout;
			let mapped = false;
			globalThis.setTimeout = ((fn: TimerHandler, ms?: number, ...args: unknown[]) => {
				const delay = ms === ORIGINAL_MS ? ((mapped = true), REPLACEMENT_MS) : ms;
				return realSetTimeout(fn, delay, ...args);
			}) as typeof setTimeout;
			try {
				const result = orig.call(this, promptText, generation, solutionSpace);
				if (DEBUG && mapped) {
					pi.logger.debug("auto-thinking-timeout: 4000ms -> 600000ms", { prompt: promptText.slice(0, 60) });
				}
				return result;
			} finally {
				globalThis.setTimeout = realSetTimeout;
			}
		};
		pi.logger.debug("auto-thinking-timeout: patch instalado (4000ms -> 600000ms)");
	} catch (error) {
		pi.logger.warn("auto-thinking-timeout: falhou ao instalar; usando o timeout padrao do OMP", {
			error: error instanceof Error ? error.message : String(error),
		});
	}
}
