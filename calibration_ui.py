"""Per-browser corner selection on a frozen frame."""
import base64
import cv2
from nicegui import ui

from handle_frame.perspective import Perspective


def jpeg_url(frame):
    ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError('Không mã hóa được ảnh.')
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode()


def calibration_panel(worker):
    points = []
    frozen = profile = candidate = None
    prompts = ('A • xa trái', 'B • xa phải', 'C • gần phải', 'D • gần trái')

    def update():
        nonlocal candidate
        candidate = None
        svg = ''
        if points:
            coords = ' '.join(f'{x},{y}' for x, y in points)
            tag = 'polygon' if len(points) == 4 else 'polyline'
            svg = f'<{tag} points="{coords}" fill="none" stroke="orange" stroke-width="2"/>'
        for label, (x, y) in zip('ABCD', points):
            svg += (f'<circle cx="{x}" cy="{y}" r="5" fill="orange" stroke="black"/>'
                    f'<text x="{x+6}" y="{y-5}" fill="white" stroke="black" '
                    f'paint-order="stroke" stroke-width="3" font-size="18">{label}</text>')
        image.set_content(svg)
        if len(points) == 4:
            try:
                candidate = Perspective(profile, points, float(near.value)-15)
                sample.set_source(jpeg_url(candidate.preview(frozen)))
                message.set_text(f'Khung đo được 30 × {candidate.length_cm:.0f} cm. Nếu khác khung thật, chọn lại các góc.')
            except ValueError as exc:
                message.set_text(str(exc))
        else:
            message.set_text('Chọn ' + prompts[len(points)])
        sample.set_visibility(candidate is not None)
        save.set_enabled(candidate is not None)
        undo.set_enabled(bool(points))

    def click(event):
        if len(points) < 4 and frozen is not None:
            points.append((float(event.image_x), float(event.image_y)))
            update()

    def back():
        if points:
            points.pop()
            update()

    def capture():
        nonlocal frozen, profile
        current = worker.snapshot
        if not current or not worker.running or worker.following:
            ui.notify('Bật camera và chờ có hình.', type='warning')
            return
        profile, frozen = current
        near.value = int(worker.view.axle_offset_cm+15) if worker.view else 20
        points.clear()
        image.set_source(jpeg_url(frozen))
        update()
        dialog.open()

    def commit():
        if worker.following or not worker.running or not candidate or not worker.snapshot or profile != worker.snapshot[0]:
            ui.notify('Camera đã đổi. Chụp lại ảnh.', type='warning')
            return
        try:
            candidate.save()
        except OSError as exc:
            ui.notify(str(exc), type='negative')
            return
        with worker.lock:
            worker.view = candidate
            worker.ready_frames = 0
        dialog.close()
        ui.notify('Đã lưu hiệu chuẩn BEV', type='positive')

    button = ui.button('Hiệu chuẩn 4 điểm', on_click=capture, icon='crop_free').props('no-caps')
    with ui.dialog() as dialog, ui.card().style('width:960px;max-width:96vw'):
        near = ui.select({v:f'Cạnh gần {v} cm · Cạnh xa {v+40} cm' for v in range(20,51,5)},
                         value=20, label='Khoảng cách từ trục sau',on_change=lambda: update()).classes('w-full')
        ui.label('Khung rộng 30 cm, dài 40 cm. Chọn hai góc xa trước, rồi gần phải và gần trái.')
        message = ui.label().classes('font-bold')
        with ui.row().classes('w-full items-start'):
            image = ui.interactive_image(on_mouse=click, cross=True).style('flex:2 1 360px;min-width:0')
            sample = ui.image().style('flex:1 1 200px;min-width:0')
        with ui.row():
            undo = ui.button('Hoàn tác', on_click=back).props('flat')
            ui.button('Chụp lại', on_click=capture).props('flat')
            ui.button('Hủy', on_click=dialog.close).props('flat')
            save = ui.button('Lưu hiệu chuẩn', on_click=commit)
    return button
