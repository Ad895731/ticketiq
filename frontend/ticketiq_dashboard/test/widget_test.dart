import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:ticketiq_dashboard/main.dart';
import 'package:ticketiq_dashboard/services/api_client.dart';

void main() {
  testWidgets('Agent signs in, generates grounded RAG fix, and resolves ticket', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    String currentStatus = 'Open';
    String? currentNotes;

    final mockClient = MockClient((request) async {
      final path = request.url.path;
      if (path == '/api/v1/auth/login') {
        return http.Response(
          jsonEncode({'access_token': 'jwt-token', 'token_type': 'bearer'}),
          200,
        );
      }
      if (path == '/api/v1/auth/me') {
        return http.Response(
          jsonEncode({
            'id': 'agent-1',
            'email': 'agent@ticketiq.dev',
            'full_name': 'Alex Agent',
            'role': 'agent',
          }),
          200,
        );
      }
      if (path == '/api/v1/tickets' && request.method == 'GET') {
        return http.Response(
          jsonEncode({
            'total': 1,
            'items': [
              {
                'id': 't-101',
                'title': 'GlobalProtect VPN error 502',
                'description': 'VPN disconnects right after SSO login.',
                'category': 'Network',
                'priority': 'High',
                'status': currentStatus,
                'created_by_id': 'u-1',
                'assigned_to_id': null,
                'resolution_notes': currentNotes,
                'created_at': '2026-12-11T10:00:00Z',
                'updated_at': '2026-12-11T10:00:00Z',
              }
            ],
          }),
          200,
        );
      }
      if (path == '/api/v1/ml/similar') {
        return http.Response(
          jsonEncode({
            'query': 'GlobalProtect VPN error 502',
            'results': [
              {
                'id': 'hist-1',
                'title': 'VPN client error 502 fix',
                'description': 'Expired client cert caused 502.',
                'category': 'Network',
                'status': 'Resolved',
                'resolution_notes': 'Clear VPN cache and renew client cert.',
                'similarity_score': 0.91,
              }
            ],
          }),
          200,
        );
      }
      if (path == '/api/v1/ml/suggest') {
        return http.Response(
          jsonEncode({
            'ticket_id': 't-101',
            'grounded': true,
            'suggested_fix': '1. Clear GlobalProtect cache.\n2. Renew VPN certificate.',
            'sources': [
              {
                'ticket_id': 'hist-1',
                'title': 'VPN client error 502 fix',
                'similarity_score': 0.91,
              }
            ],
            'confidence_note': 'Grounded in 1 historical ticket.',
          }),
          200,
        );
      }
      if (path == '/api/v1/tickets/t-101' && request.method == 'PATCH') {
        final body = jsonDecode(request.body) as Map<String, dynamic>;
        currentStatus = body['status'] as String? ?? currentStatus;
        currentNotes = body['resolution_notes'] as String? ?? currentNotes;
        return http.Response(
          jsonEncode({
            'id': 't-101',
            'title': 'GlobalProtect VPN error 502',
            'description': 'VPN disconnects right after SSO login.',
            'category': 'Network',
            'priority': 'High',
            'status': currentStatus,
            'created_by_id': 'u-1',
            'assigned_to_id': null,
            'resolution_notes': currentNotes,
            'created_at': '2026-12-11T10:00:00Z',
            'updated_at': '2026-12-11T10:05:00Z',
          }),
          200,
        );
      }
      return http.Response('Not found', 404);
    });

    final apiClient = TicketIqApiClient(
      baseUrl: 'http://localhost:8000',
      httpClient: mockClient,
    );

    await tester.pumpWidget(TicketIqApp(apiClient: apiClient));

    // Sign in
    await tester.enterText(
      find.byKey(const Key('email_field')),
      'agent@ticketiq.dev',
    );
    await tester.enterText(
      find.byKey(const Key('password_field')),
      'StrongPass123!',
    );
    await tester.tap(find.byKey(const Key('auth_submit_btn')));
    await tester.pumpAndSettle();

    // Verify queue & triage display
    expect(find.text('GlobalProtect VPN error 502'), findsAtLeastNWidgets(1));
    expect(find.text('AI Category: Network'), findsOneWidget);
    expect(find.text('AI Priority: High'), findsOneWidget);
    expect(find.text('VPN client error 502 fix'), findsOneWidget);

    // Generate RAG suggestion
    await tester.tap(find.byKey(const Key('generate_rag_btn')));
    await tester.pumpAndSettle();

    expect(find.text('AI Grounded Resolution'), findsOneWidget);
    expect(
      find.text('1. Clear GlobalProtect cache.\n2. Renew VPN certificate.'),
      findsOneWidget,
    );

    // Insert and mark ticket resolved
    await tester.tap(find.byKey(const Key('insert_resolve_btn')));
    await tester.pumpAndSettle();

    expect(currentStatus, 'Resolved');
    expect(find.text('Network • High • Resolved'), findsOneWidget);
  });
}
