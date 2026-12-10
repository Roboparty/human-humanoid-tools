import type { Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import {
  configureDesktopSession,
  desktopSessionHeaderUrls
} from '../src/main/security/configure-session'

describe('desktop session security boundary', () => {
  it('scopes auth headers to the exact localhost HTTP origin and Teleop WebSocket path', () => {
    expect(desktopSessionHeaderUrls('http://127.0.0.1:43123')).toEqual([
      'http://127.0.0.1:43123/*',
      'ws://127.0.0.1:43123/ws/teleop'
    ])
    expect(desktopSessionHeaderUrls('https://127.0.0.1:43123/ignored')).toEqual([
      'https://127.0.0.1:43123/*',
      'wss://127.0.0.1:43123/ws/teleop'
    ])
  })

  it('denies renderer permissions and injects X-HHTools-Session below the renderer boundary', () => {
    let checkHandler: (() => boolean) | undefined
    let requestHandler: ((wc: unknown, perm: unknown, cb: (allowed: boolean) => void) => void) | undefined
    let registeredFilter: { urls: string[] } | undefined
    let headerListener: ((
      details: { requestHeaders: Record<string, string> },
      cb: (response: { requestHeaders: Record<string, string> }) => void
    ) => void) | undefined

    const session = {
      setPermissionCheckHandler: vi.fn((fn) => {
        checkHandler = fn
      }),
      setPermissionRequestHandler: vi.fn((fn) => {
        requestHandler = fn
      }),
      webRequest: {
        onBeforeSendHeaders: vi.fn((filter, listener) => {
          registeredFilter = filter
          headerListener = listener
        })
      }
    } as unknown as Session

    configureDesktopSession(session, 'http://127.0.0.1:43123', 'secret-token')

    expect(checkHandler?.()).toBe(false)
    const permCallback = vi.fn()
    requestHandler?.(null, 'media', permCallback)
    expect(permCallback).toHaveBeenCalledWith(false)

    expect(registeredFilter).toEqual({
      urls: ['http://127.0.0.1:43123/*', 'ws://127.0.0.1:43123/ws/teleop']
    })

    const headerCallback = vi.fn()
    headerListener?.({ requestHeaders: { Host: '127.0.0.1:43123' } }, headerCallback)
    expect(headerCallback).toHaveBeenCalledWith({
      requestHeaders: {
        Host: '127.0.0.1:43123',
        'X-HHTools-Session': 'secret-token'
      }
    })
  })
})
