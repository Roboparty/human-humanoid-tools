import type { Session } from 'electron'

export function desktopSessionHeaderUrls(origin: string): string[] {
  const parsed = new URL(origin)
  const wsProtocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:'
  return [`${parsed.origin}/*`, `${wsProtocol}//${parsed.host}/ws/teleop`]
}

export function configureDesktopSession(session: Session, origin: string, secret: string): void {
  // The current desktop feature set needs no camera, microphone, geolocation, or notifications.
  session.setPermissionCheckHandler(() => false)
  session.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false))

  // Inject authentication in Electron's network layer so renderer JavaScript cannot read the secret.
  session.webRequest.onBeforeSendHeaders(
    { urls: desktopSessionHeaderUrls(origin) },
    (details, callback) => {
      details.requestHeaders['X-HHTools-Session'] = secret
      callback({ requestHeaders: details.requestHeaders })
    }
  )
}
