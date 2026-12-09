from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'Quy_trinh_phat_trien_V1_den_V9.docx'
d = Document()
s = d.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.top_margin, s.bottom_margin = Cm(1.8), Cm(1.8)
s.left_margin, s.right_margin = Cm(2.1), Cm(2.1)
for name in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2']:
    st = d.styles[name]
    st.font.name = 'Arial'
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.font.size = Pt({'Title':24,'Subtitle':12,'Heading 1':17,'Heading 2':12}.get(name,10.5))
    st.paragraph_format.space_after = Pt(7)
    st.paragraph_format.line_spacing = 1.12
d.styles['Heading 1'].paragraph_format.space_before = Pt(0)
d.styles['Heading 2'].paragraph_format.space_before = Pt(10)
d.core_properties.title = 'Quy trình phát triển bộ điều khiển tòa nhà từ V1 đến V9'
d.core_properties.subject = 'Diễn tiến kỹ thuật và công sức phát triển'
d.core_properties.author = 'Dự án ML H2O'

def p(t): return d.add_paragraph(t)
def h(t): return d.add_heading(t,2)
def page(t):
    d.add_page_break()
    d.add_heading(t,1)
def table(headers, rows, widths):
    t = d.add_table(rows=1, cols=len(headers)); t.autofit=False
    for c,w in zip(t.columns,widths): c.width=Cm(w)
    for c,v in zip(t.rows[0].cells,headers): c.text=v
    pr=t.rows[0]._tr.get_or_add_trPr(); pr.append(OxmlElement('w:tblHeader'))
    for row in rows:
        for c,v in zip(t.add_row().cells,row): c.text=str(v)
    for i,row in enumerate(t.rows):
        for j,c in enumerate(row.cells):
            c.width=Cm(widths[j]); c.vertical_alignment=1
            cp=c._tc.get_or_add_tcPr()
            sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E7EDF3' if i==0 else ('F6F8FA' if i%2==0 else 'FFFFFF')); cp.append(sh)
            borders=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                x=OxmlElement('w:'+edge); x.set(qn('w:val'),'single'); x.set(qn('w:sz'),'4'); x.set(qn('w:color'),'D9D9D9'); borders.append(x)
            cp.append(borders)
            margins=OxmlElement('w:tcMar')
            for edge in ['top','left','bottom','right']:
                x=OxmlElement('w:'+edge); x.set(qn('w:w'),'85'); x.set(qn('w:type'),'dxa'); margins.append(x)
            cp.append(margins)
            for para in c.paragraphs:
                para.paragraph_format.space_after=Pt(3)
                para.paragraph_format.space_before=Pt(3)
                for r in para.runs: r.font.size=Pt(9.5); r.bold=(i==0)
    p('')

d.add_heading('Quy trình phát triển bộ điều khiển tòa nhà từ V1 đến V9',0)
d.add_paragraph('Diễn tiến kỹ thuật và công sức phân tích triển khai kiểm chứng',style='Subtitle')
p('Tài liệu phục vụ báo cáo bài tập lớn về điều khiển năng lượng tòa nhà. Nội dung giải thích các phiên bản V1 đến V9 đã thay đổi như thế nào, vì sao cần thay đổi và công sức phát triển thể hiện ở những công việc nào.')
p('Quá trình phát triển đi từ mô hình nhiệt và điều khiển dự đoán cơ bản đến mô hình nhiều phòng, học tham số trực tuyến, tối ưu vận hành thiết bị và tận dụng nhiệt dự trữ. Thành quả bao gồm mã nguồn, công cụ đánh giá, các thử nghiệm không thành công và bằng chứng về giới hạn của giải pháp.')
h('Bài toán cần giải quyết')
p('Bộ điều khiển nhận nhiệt độ, trạng thái thiết bị, thông tin người sử dụng, thời gian và thời tiết để chọn hành động cho hệ thống điều hòa và thông gió HVAC. Mỗi bước mô phỏng kéo dài 5 phút; một lượt đầy đủ gồm 8.640 bước tương ứng 30 ngày. Hệ thống phải thích nghi với các tòa nhà có cấu trúc khác nhau.')
p('Hàm thưởng cân bằng tiện nghi và năng suất với chi phí năng lượng và phát thải carbon. Loss càng thấp càng tốt. Vì vậy, giảm điện nhưng làm người trong phòng quá nóng hoặc quá lạnh chưa chắc cải thiện kết quả.')
h('Nguyên lý chung của các phiên bản')
p('Đọc cảm biến → ước lượng trạng thái nhiệt → cập nhật mô hình → dự đoán các phương án → chọn hành động → quan sát phản ứng thực tế. Chu trình lặp lại sau mỗi bước mô phỏng.')
table(['Thành phần','Vai trò'],[
('Mô hình nhiệt','Mô tả trao đổi nhiệt giữa không khí, tường sàn, môi trường và các phòng.'),
('Kalman','Ước lượng trạng thái khó đo trực tiếp và xử lý thông tin cảm biến.'),
('RLS','Cập nhật tham số từ dữ liệu vận hành, thể hiện rõ từ V5.'),
('MPC','Dự đoán tương lai gần, so sánh lựa chọn rồi thực hiện hành động hiện tại.')],[3.1,13.7])
p('V1 đến V9 hiện chưa dùng neural network, mô hình huấn luyện trước hoặc học tăng cường RL. Phần học trực tuyến của tham số cần được phân biệt với việc huấn luyện mạng nơ ron.')

page('Giai đoạn xây dựng nền tảng từ V1 đến V3')
h('V1 xây dựng bộ điều khiển dự đoán')
p('V1 mô hình hóa hai trạng thái nhiệt cho từng phòng: nhiệt độ không khí và nhiệt độ khối tích nhiệt như tường, sàn, nội thất. Bộ quan sát Kalman ước lượng hai trạng thái; MPC dự đoán ngắn hạn để lựa chọn điều khiển. Nhờ đó, quyết định có xét việc tường còn nóng hoặc lạnh và sẽ tiếp tục ảnh hưởng đến không khí.')
p('Công sức kỹ thuật nằm ở việc chuyển kiến thức vật lý thành phương trình, ánh xạ quan sát và hành động theo cấu trúc tòa nhà, thiết lập bộ quan sát và xử lý lịch có người. Đây là nền móng để các phiên bản sau có thể cải tiến từng phần.')
h('V2 làm ổn định mô hình và tính chi phí vận hành')
p('V2 chuyển sang cách rời rạc hóa implicit cho mô hình nhiệt hai trạng thái, giúp tính toán ổn định hơn. Phần lựa chọn hành động xét rõ hơn công suất quạt, làm lạnh, bơm, nhiên liệu, giá năng lượng và carbon. Việc điều khiển chuyển dần sang cân bằng tiện nghi với chi phí trong nhiều bước tương lai.')
p('Khối lượng công việc gồm kiểm tra đơn vị, liên hệ phương trình với thiết bị trong simulator và hiệu chỉnh các thành phần chi phí. Sai số ở đây có thể khiến hệ thống chọn hành động có vẻ rẻ trong mô hình nhưng tốn năng lượng khi chạy thực tế.')
h('V3 sửa cách sử dụng nhiệt trong bình nước nóng')
p('V3 giữ nền tảng V2 và tập trung vào nhiệt dự trữ của bình nước nóng. Nếu hạ nhiệt độ đặt quá sớm khi vẫn cần sưởi, bình có thể thiếu nhiệt cho các bước sau. Phiên bản này bổ sung logic giữ nước đủ nóng khi cần và cho phép tận dụng nhiệt còn lại vào cuối ngày.')
p('Đây là thay đổi tương đối tập trung. Công sức chủ yếu nằm ở tìm nguyên nhân hành vi bất lợi, sửa đúng cơ chế và chạy lại để kiểm tra, thay vì xây một kiến trúc mới.')
table(['Bản','Trọng tâm công sức','Độ phức tạp tương đối'],[
('V1','Dựng mô hình, bộ quan sát và vòng điều khiển','Cao ở giai đoạn nền tảng'),
('V2','Làm lại động học và mô hình chi phí','Cao'),
('V3','Chẩn đoán và sửa quản lý nhiệt bình nước','Vừa')],[1.2,10.0,5.6])
p('Các mức công sức là nhận định kỹ thuật theo phạm vi thay đổi. Chúng không đại diện cho số giờ làm việc hay số người tham gia.')

page('Giai đoạn nâng chất lượng mô hình từ V4 đến V5')
h('V4 bù độ trễ và dự đoán phản hồi nhiều bước')
p('V4 xử lý việc quan sát nhiệt độ chậm một bước so với trạng thái vật lý. Bộ điều khiển sử dụng lịch sử hành động để cập nhật trạng thái ở thời điểm cũ, sau đó dự đoán tiến đến hiện tại. Điều này giúp tránh ra quyết định từ một trạng thái đã lỗi thời.')
p('MPC đồng thời mô phỏng các phản ứng điều khiển trong những bước tương lai, bổ sung chuẩn bị nhiệt trước giờ có người và xem xét giá trị nhiệt còn lại ở cuối khoảng dự đoán. Nếu chỉ nhìn đoạn tương lai ngắn, hệ thống có thể tiết kiệm ngay trước mắt nhưng làm phát sinh nhu cầu lớn ngay sau đó.')
p('Công sức lớn nằm ở căn chỉnh thứ tự thời gian giữa cảm biến, hành động và mô hình. Lỗi lệch một bước thường vẫn cho chương trình chạy được nhưng làm dự đoán sai có hệ thống, nên cần kiểm tra hành vi qua nhiều bước.')
h('V5 mô hình hóa trao đổi nhiệt giữa các phòng')
p('V5 biểu diễn các phòng như một mạng liên kết. Những phòng kề nhau có thể trao đổi nhiệt; thông tin hình học hỗ trợ xác định quan hệ này. Mô hình vì vậy mô tả tốt hơn tình huống một phòng nóng truyền nhiệt sang phòng bên cạnh.')
p('RLS có điều chuẩn cập nhật các tham số nhiệt của từng phòng trong giới hạn hợp lý về vật lý. Biên an toàn tiện nghi được điều chỉnh theo sai số dự đoán và chi phí, thay vì luôn giữ một khoảng đệm cố định. Phần áp suất gió cũng được tính theo nhu cầu của phòng giới hạn.')
p('Công sức chuyển sang quản lý mô hình nhiều phòng, tính ổn định của việc học trực tuyến và sự cân bằng giữa tiết kiệm với rủi ro vi phạm tiện nghi. Sửa một phòng có thể ảnh hưởng các phòng khác, nên kiểm tra riêng một tình huống là chưa đủ.')
h('Ví dụ về giá trị của mô hình')
p('Hai phòng có cùng nhiệt độ hiện tại nhưng phòng thứ nhất nhận nhiệt từ phòng bên cạnh và có tường nóng hơn. Bộ điều khiển chỉ nhìn nhiệt độ sẽ xử lý giống nhau; mô hình trạng thái và liên kết phòng có thể dự đoán phòng thứ nhất sẽ nóng nhanh hơn để phân bổ gió phù hợp.')
h('Kết quả cần diễn giải')
p('Trong vòng sàng lọc local đã lưu, V3 đến V4 tạo bước giảm loss rõ hơn V4 đến V5. Điều này cho thấy sửa đúng độ trễ và cấu trúc dự đoán có thể đem lại lợi ích lớn; thêm chi tiết mô hình vẫn cần được xác nhận bằng số đo.')

page('Giai đoạn phối hợp thiết bị và tăng tốc từ V6 đến V8')
h('V6 phối hợp bình nước nóng bơm và lịch khởi động')
p('V6 mô tả chi tiết hơn tốc độ gia nhiệt, nhiệt dung bình, thất thoát nhiệt và kinh tế vận hành bơm. Bộ điều khiển sử dụng xu hướng nhiệt độ ngoài trời và chu kỳ ngày trước để dự báo; so sánh chuẩn bị nhiệt ngay với chờ thêm trước giờ có người.')
p('Công sức nằm ở kết nối mô hình nhiệt tòa nhà với động học thiết bị và chi phí theo thời gian. Đây là tối ưu dựa trên mô hình và các phương án được xét, không phải bảo đảm tìm được tối ưu toàn cục cho toàn bộ tòa nhà.')
h('V7 giảm thời gian tính toán')
p('V7 giữ kiến trúc chính của V6, tính nhiều phương án cùng lúc, loại các trạng thái gần trùng nhau và thu gọn tập ứng viên tương lai. Một số giới hạn mô hình và xử lý thời điểm buổi sáng được điều chỉnh thêm.')
p('Công sức ở giai đoạn này là tối ưu chương trình trong khi vẫn giữ lựa chọn hữu ích. Trong vòng sàng lọc, thời gian đo được giảm từ khoảng 20,01 xuống 10,66 mili giây mỗi quyết định; loss V7 lại hơi cao hơn V6. Thời gian chạy chịu ảnh hưởng tải máy nên chỉ nên dùng như chỉ báo trong lần đo đó.')
h('V8 sửa sự nhất quán của phép trộn gió')
p('V8 kế thừa V7 và sửa nhiệt độ gió hồi theo lưu lượng thực của từng phương án đang xét, thay vì lấy lưu lượng từ bước trước. Khi thay đổi phân phối gió giữa các phòng, nhiệt độ gió hồi cũng phải thay đổi tương ứng.')
p('Số dòng sửa ít nhưng vẫn cần đọc chuỗi tính toán, kiểm tra chiều dữ liệu và chạy so sánh ghép cặp. Trên vòng thử ban đầu gồm hai khí hậu trong 7 ngày, mức giảm loss khoảng 0,0051 phần trăm; đây là cải thiện rất nhỏ, không nên diễn giải thành bước nhảy lớn.')
table(['Bản','Công việc nổi bật','Điều cần kiểm chứng'],[
('V6','Phối hợp dự báo, bình nước và bơm','Chuẩn bị sớm có tiết kiệm tổng chi phí không'),
('V7','Vector hóa và giảm ứng viên','Tăng tốc có làm bỏ mất phương án tốt không'),
('V8','Sửa tính gió hồi theo ứng viên','Phép trộn nhất quán và hiệu quả đo được')],[1.2,7.6,8.0])

page('Giai đoạn phát triển V9 và lựa chọn phương án')
h('Giả thuyết cải tiến')
p('Nếu ngoài trời đang mát và dự báo sau đó cần làm lạnh, chạy quạt để làm mát sớm có thể giảm điện máy lạnh về sau. Tuy nhiên, quạt vẫn tiêu thụ điện và làm mát quá mức có thể ảnh hưởng tiện nghi. V9 so sánh chi phí trước mắt với giá trị lạnh dự trữ dự kiến để quyết định.')
h('Các thay đổi được giữ trong V9')
p('Thứ nhất, lựa chọn làm mát bằng gió ngoài vào ban đêm có xét giá trị nhiệt dự trữ và dự báo từ lịch sử quan sát. Thứ hai, cho phép tích lạnh trong giờ có người khi phòng vẫn nằm trong giới hạn tiện nghi và có lợi ích dự kiến. Nhiệt tích trong tường và sàn giúp dịch chuyển một phần nhu cầu làm lạnh sang thời điểm thuận lợi.')
p('Thứ ba, xét thêm lựa chọn dùng gió ngoài ấm hỗ trợ sưởi khi phù hợp. Thứ tư, sửa cách tính giá trị nhiệt tương lai theo từng ứng viên. Trước đó, một phép trung bình trên cả lô có thể khiến giá trị của một ứng viên phụ thuộc vào những ứng viên khác được tính cùng.')
h('Những hướng đã thử nhưng chưa chọn')
table(['Biến thể','Kết quả và quyết định'],[
('Làm lạnh hoặc sưởi theo xung','Lợi ích gần như không có hoặc hơi kém trong phạm vi thử; không giữ trong bản cuối.'),
('Lập lịch thời điểm chạy đêm','Có thử nghiệm nhưng chưa cho bằng chứng đủ mạnh để thay phương án đã chọn.'),
('Tích lạnh kèm sưởi bù','Có kết quả hứa hẹn ở một trường hợp; chưa đủ kiểm chứng rộng nên chưa đưa vào bản cuối.')],[5.0,11.8])
h('Công sức thực tế của V9')
p('Công việc gồm hình thành giả thuyết, xây các biến thể riêng, xử lý giới hạn an toàn cho các phòng, kiểm tra tính hợp lệ của hành động, chạy sàng lọc, chạy kịch bản khác và chạy đủ 30 ngày. Sau đó đối chiếu mã nguồn bản đã đo với file V9 giao để tránh kết luận từ nhầm phiên bản.')
p('Bản V9 cuối tương đương hành vi với biến thể v_9_bank đã benchmark; hồ sơ promotion.json ghi nhận chỉ đổi nhãn policy và tên biến cấu hình. Các biến thể thử được lưu riêng trong submissions/experiments để giữ dấu vết nghiên cứu.')

page('Kết quả đánh giá và phạm vi kết luận')
p('Vòng sàng lọc dưới đây dùng cùng building_train_8, năm khí hậu, 2.016 bước mỗi trường hợp tương ứng 7 ngày và occupancy seed 17321. Các giá trị là loss trung bình local; càng thấp càng tốt.')
table(['Phiên bản','Loss trung bình','Giảm so với V1'],[
('V1','0,03236303','0,00%'),('V2','0,00823279','74,56%'),('V3','0,00778181','75,95%'),('V4','0,00675653','79,12%'),('V5','0,00670804','79,27%'),('V6','0,00664211','79,48%'),('V7','0,00664326','79,47%'),('V8','0,00664192','79,48%'),('V9','0,00661908','79,55%')],[4.2,6.3,6.3])
p('V1 đến V7 lấy từ báo cáo sàng lọc; V8 và V9 lấy từ vòng phát triển tương ứng trên cùng năm kịch bản. Công thức giảm loss là lấy chênh lệch so với mốc rồi chia cho loss của mốc. Không dùng các số này để suy ra thứ hạng Kaggle.')
h('Kiểm chứng riêng V9 so với V8')
table(['Nhóm đánh giá','Phạm vi','Loss V8','Loss V9','Giảm'],[
('Phát triển','5 ca × 7 ngày','0,00664192','0,00661908','0,3440%'),
('Kiểm chứng khác','4 ca × 7 ngày','0,00598127','0,00596271','0,3104%'),
('Đủ thời lượng','3 ca × 30 ngày','0,00576325','0,00567955','1,4523%')],[3.4,3.5,3.4,3.4,3.1])
p('Ba ca đủ thời lượng đều thuộc building_train_8 với Denver, Phoenix và Singapore. Bốn ca kiểm chứng ngắn thuộc hai tòa nhà khác; trong đó hai ca hơi kém hơn V8. Vì vậy, kết quả hỗ trợ lợi ích trung bình trong phạm vi đã thử, chưa chứng minh V9 luôn tốt hơn.')
p('Chưa chạy đủ 30 kịch bản công khai với toàn bộ 30 ngày và chưa đánh giá nhiều seed người sử dụng. Mốc Kaggle 0.00952 do người dùng cung cấp chưa xác định phiên bản; hiện chưa có bằng chứng V9 vượt mốc đó trên hệ thống chấm thi.')

page('Công sức phát triển và cách ghi nhận đóng góp')
p('Công sức nên được trình bày qua đầu việc và sản phẩm kiểm chứng. Số dòng mã không đo được độ khó: sửa vài dòng về độ trễ hoặc trộn gió có thể cần phân tích dài; một biến thể nhiều dòng vẫn có thể không cải thiện kết quả.')
table(['Nhóm công việc','Công sức thể hiện ở đâu','Sản phẩm có thể kiểm tra'],[
('Hiểu bài toán','Đọc quan sát, hành động, thiết bị và hàm thưởng','Mô tả bài toán và ánh xạ giao diện policy'),
('Đọc và phân tích mã','Theo dõi luồng trạng thái, thời gian và đơn vị','So sánh V1 đến V9 và giả thuyết lỗi'),
('Mô hình và thuật toán','Thiết kế động học, chi phí và giới hạn','Phương trình và phần triển khai tương ứng'),
('Lập trình','Xử lý nhiều phòng và nhiều loại tòa nhà','Các file policy và biến thể độc lập'),
('Kiểm tra','Kiểm tra hành động, tính nhất quán và hồi quy','Bộ kiểm tra trong tools'),
('Thực nghiệm','Chạy ghép cặp, theo dõi và phân tích thất bại','Kết quả, cấu hình, seed và dấu nhận dạng mã'),
('Tổng hợp','Chọn bản cuối và giới hạn kết luận','Báo cáo so sánh và hồ sơ promotion')],[3.3,7.4,6.1])
h('Phân biệt phát triển mới với phần kế thừa')
p('V1 đến V7 đã có trong repository tại thời điểm bắt đầu phiên làm việc. Tài liệu này phân tích diễn tiến kỹ thuật của các bản đó; việc kế thừa không tự tạo bằng chứng rằng người làm báo cáo là tác giả ban đầu. Phần V8, V9 và công cụ đánh giá trong quá trình trao đổi có AI hỗ trợ phân tích và lập trình.')
p('Người làm báo cáo cần xác nhận phần mình trực tiếp thực hiện: lựa chọn mục tiêu, đọc và giải thích mã, quyết định thí nghiệm, chạy hoặc kiểm tra kết quả, và viết nhận xét. Những phần do AI sinh hoặc đề xuất nên được ghi nhận theo quy định môn học.')
h('Cách trình bày mức công sức')
p('Có thể mô tả V1 và V2 là giai đoạn dựng nền tảng; V4 đến V6 là giai đoạn tăng độ sâu mô hình; V7 là tối ưu tính toán; V8 là sửa tập trung; V9 là nghiên cứu và sàng lọc nhiều phương án. Đó là phân loại độ khó kỹ thuật, không phải bảng chấm công. Nếu cần báo cáo giờ làm, hãy dùng nhật ký thực tế và tách thời gian thao tác khỏi thời gian máy chạy mô phỏng.')

page('Vai trò của AI và hồ sơ minh chứng')
h('AI hỗ trợ những công việc nào')
p('Trong quá trình trao đổi, AI hỗ trợ giải thích bài toán và các phiên bản, phân tích mã nguồn, xây công cụ so sánh, đề xuất và triển khai biến thể V8 đến V9, kiểm tra kết quả và tổng hợp tài liệu. Việc tìm hiểu neural network và RL thuộc phần khảo sát kiến thức; các phương pháp đó chưa được triển khai trong V9.')
table(['Mục đích hỏi AI','Ví dụ nội dung trao đổi'],[
('Hiểu hệ thống','Giải thích V1 đến V9 và vai trò của mô hình nhiệt, Kalman, RLS, MPC.'),
('Đánh giá','Lập bảng cải tiến và kiểm tra V8, V9 có thực sự tốt hơn không.'),
('Cải tiến','Tìm hướng giảm loss, thử tận dụng gió ngoài và nhiệt dự trữ.'),
('Khảo sát kiến thức','Neural network là gì; mô hình tự tạo dữ liệu; RL có áp dụng được không.'),
('Viết báo cáo','Trình bày quy trình, đóng góp, công sức và việc sử dụng AI.')],[4.0,12.8])
p('Các câu trên là bản tổng hợp nội dung, không phải trích nguyên văn toàn bộ prompt. Nếu cần phụ lục nhật ký AI, nên lưu câu hỏi thực tế, phản hồi quan trọng, quyết định chấp nhận hoặc loại bỏ và bằng chứng kiểm tra tương ứng.')
h('Nguồn nội bộ để đối chiếu')
p('1. submissions/physics/adaptive_empc/ (V1–V7, V9), submissions/hybrid/physics_ml/ (V8-ML, V10) và submissions/registry.json: mã nguồn và hồ sơ quản lý tập trung các phiên bản trong thư mục làm việc.')
p('2. submissions/experiments/v8_mixing/ và submissions/experiments/v9_thermal_storage/: bản lưu trữ V8-mixing cùng các biến thể thử nghiệm của V9 (night, pulse, water, model, schedule, bank và temper).')
p('3. tools/benchmark_versions.py và tools/compare_policies.py: công cụ chạy mô phỏng và so sánh các lượt ghép cặp.')
p('4. results/v1_v7_screening/report.txt: kết quả sàng lọc V1 đến V7 và thử nghiệm V8 ban đầu.')
p('5. results/v9_report/report.txt và report.json: các nhóm kết quả phát triển, kiểm chứng khác và đủ 30 ngày của V9.')
p('6. results/v9_report/promotion.json: dấu nhận dạng mã nguồn và xác nhận bản V9 giao tương đương biến thể đã đo.')
h('Nhận xét rút ra từ quá trình phát triển')
p('Bước tiến lớn xuất hiện khi mô hình và thông tin thời gian được xử lý đúng. Khi nền tảng đã tốt, mức tăng nhỏ đòi hỏi thử nghiệm chặt chẽ hơn. Một báo cáo có sức thuyết phục cần nối rõ vấn đề phát hiện với thay đổi trong code, số đo sau thay đổi và giới hạn của kết luận. Những thử nghiệm bị loại cũng là bằng chứng của quá trình phát triển có kiểm chứng.')

# Discreet page numbering supports navigation through the technical report.
footer=s.footer.paragraphs[0]; footer.alignment=2
r=footer.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); r._r.addnext(fld)
OUT.parent.mkdir(parents=True,exist_ok=True)
d.save(OUT)
check = Document(OUT)
assert len(check.tables) == 8, len(check.tables)
assert len(check.paragraphs) > 70
assert all(any(term in para.text for para in check.paragraphs) for term in ['V1', 'V9', 'Công sức', 'Vai trò của AI'])
print(OUT)
