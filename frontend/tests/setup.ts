import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import { queryClient } from "../src/app/queryClient";
import { resetMonitoringKeyForTests } from "../src/services/apiClient";

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class ResizeObserverMock {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
  });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
    x: 0, y: 0, top: 0, left: 0, right: 800, bottom: 260,
    width: 800, height: 260, toJSON: () => ({}),
  } as DOMRect);
});

afterEach(() => {
  cleanup();
  queryClient.clear();
  resetMonitoringKeyForTests();
  vi.unstubAllGlobals();
});
