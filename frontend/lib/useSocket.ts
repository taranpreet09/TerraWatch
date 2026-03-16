import { useEffect, useRef } from "react";
import { io, Socket } from "socket.io-client";
import type { ProgressEvent } from "./types";

export function useSocket(serverUrl: string) {
  const socketRef = useRef<Socket | null>(null);

  useEffect(() => {
    socketRef.current = io(serverUrl, { transports: ["websocket", "polling"] });

    socketRef.current.on("connect", () => {
      console.log("🔌 Connected to TerraWatch socket");
    });

    return () => {
      socketRef.current?.disconnect();
    };
  }, [serverUrl]);

  function subscribeToJob(jobId: string, callback: (event: ProgressEvent) => void) {
    const socket = socketRef.current;
    if (!socket) return () => {};

    socket.emit("subscribe", jobId);

    const handler = (event: ProgressEvent) => callback(event);
    socket.on("progress", handler);

    return () => {
      socket.off("progress", handler);
    };
  }

  return { subscribeToJob };
}